"""Research Agent: multi-step retrieval + reasoning with strict source citations.

Safeguards (all enforced in code, not left to the model):
1. SCOPE   - a question that names a company only searches that company's document(s); follow-ups
             inherit the company from the conversation; asking about a company that is not in the
             workspace is refused instead of being answered from other companies' filings.
2. BALANCE - retrieved passages are picked round-robin across documents and trimmed to the prompt budget.
3. GROUNDING - every figure in the answer must literally appear in a source the answer cites.
             Otherwise the figure is marked unverified and the answer is NOT marked grounded.
"""
import re

import config
import db
import llm
from agents import document_agent

PLAN_SYSTEM = "You break financial research questions into search sub-questions. Return JSON only."
PLAN_PROMPT = """Conversation so far:
{history}

Companies in scope: {scope}
New question: {q}

Break it into 1-4 short, self-contained sub-questions that can each be answered by searching a company
filing (mention the company or metric explicitly; resolve pronouns using the conversation; only use the
companies in scope).
Return a JSON array of strings."""

ANS_SYSTEM = """You are a financial research assistant. Answer using ONLY the numbered sources.
Rules:
- Work step by step: "Step 1: ...", "Step 2: ...", then "Answer: ...".
- Cite every factual claim with its source label like [S3]. Several labels are allowed: [S1][S4].
- Answer only about the companies in SCOPE. Ignore any other company.
- Copy every figure exactly as printed in the source, with its unit and fiscal period. Do not round,
  convert, add, subtract or compute new figures. Use the column that matches the period asked about.
- If the sources do not contain the information, say "Not found in the provided documents." for that part.
- Never use outside knowledge. Do not invent figures. Plain text, no markdown tables."""

ANS_PROMPT = """Question: {q}

SCOPE: {scope}
Sub-questions investigated: {plan}

SOURCES:
{sources}
"""

COMPARE_WORDS = re.compile(r"\b(compare|compared|comparison|versus|vs\.?|both|each|all companies|peers?|"
                           r"rank|which company|which one|better than|between)\b", re.I)
GENERIC = {"annual", "report", "reports", "form", "pdf", "final", "the", "inc", "corp", "corporation", "ltd",
           "limited", "company", "and", "of", "financial", "statements", "results", "earnings", "fiscal", "year"}
TICKERS = {"nvidia": ["nvda"], "intel": ["intc"], "apple": ["aapl"], "microsoft": ["msft"],
           "amazon": ["amzn"], "tesla": ["tsla"], "alphabet": ["googl", "goog"]}


# ---------- scope ----------
def aliases(doc) -> list:
    """Lower-case names a user may use for a document: company, distinctive filename words, tickers."""
    names = set()
    company = (doc.get("company") or "").strip().lower()
    if company and company != "unknown":
        names.add(company)
    for tok in re.split(r"[^a-z0-9]+", (doc.get("filename") or "").rsplit(".", 1)[0].lower()):
        if len(tok) >= 3 and not tok.isdigit() and tok not in GENERIC and not re.fullmatch(r"(fy)?\d+k?", tok):
            names.add(tok)
    for n in list(names):
        names.update(TICKERS.get(n, []))
    return sorted(names, key=len, reverse=True)


def _mentions(text: str, doc) -> bool:
    return any(re.search(rf"\b{re.escape(a)}\b", text or "", re.I) for a in aliases(doc))


def _label(doc) -> str:
    if doc.get("company"):
        return doc["company"]
    names = aliases(doc)
    return names[-1].title() if names else (doc.get("filename") or doc.get("id", "?"))


def _known_elsewhere(doc_ids):
    """Companies we know by name but that are not in this workspace: other indexed documents, files sitting
    in data/uploads or data/seed that were never indexed, and a few well-known tickers/names."""
    out = [d for d in db.all_documents() if d["id"] not in doc_ids]
    seen = {d["filename"] for d in out} | {d["filename"] for d in db.all_documents()}
    for folder in (config.UPLOAD_DIR, config.SEED_DIR):
        out += [{"company": "", "filename": f.name} for f in sorted(folder.glob("*"))
                if f.suffix.lower() in (".pdf", ".txt") and f.name not in seen]
    out += [{"company": name, "filename": ""} for name in TICKERS]
    return out


def resolve_scope(question: str, doc_ids: list, history: list | None = None):
    """Decide which documents a question may use.
    Returns (scoped_doc_ids, missing_company_names). `missing` lists companies the question names that are
    in the database but not in this workspace (the caller refuses rather than answer from other filings)."""
    docs = [d for d in (db.get_document(i) for i in doc_ids) if d]
    named = [d for d in docs if _mentions(question, d)]
    if named:
        return [d["id"] for d in named], []
    elsewhere = [d for d in _known_elsewhere(doc_ids) if _mentions(question, d)]
    if elsewhere:
        return [], sorted({_label(d) for d in elsewhere})
    if not COMPARE_WORDS.search(question or ""):
        for m in reversed([m for m in (history or []) if m.get("role") == "user"][-4:]):
            inherited = [d for d in docs if _mentions(m["content"], d)]
            if inherited:                         # follow-up like "how did it change?"
                return [d["id"] for d in inherited], []
    return list(doc_ids), []


# ---------- figure grounding ----------
_MONTHS = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
_NOISE = [r"\[S\d+\]", r"(?im)^\s*\d+[.)]\s", r"\bFY\s?'?\d{2,4}\b", r"\bQ[1-4]\b",
          r"\b(?:p|pp|page|pages)\.?\s*\d+(?:\s*[-–]\s*\d+)?", r"\bstep\s*\d+",
          rf"\b{_MONTHS}\s+\d{{1,2}}(?:,\s*\d{{4}})?", r"\b(?:19|20)\d\d\b"]
_NUM = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(\s?%)?")


def _norm(num: str) -> str:
    n = num.replace(",", "")
    return n.rstrip("0").rstrip(".") if "." in n else n.lstrip("0") or "0"


def source_figures(text: str) -> set:
    return {_norm(m.group(1)) for m in _NUM.finditer(text or "")}


def claimed_figures(text: str) -> list:
    """Figures a sentence asserts (years, fiscal-period tags, page refs and tiny counts are ignored)."""
    for rx in _NOISE:
        text = re.sub(rx, " ", text, flags=re.I)
    out = []
    for m in _NUM.finditer(text):
        raw, pct = m.group(1), bool(m.group(2))
        if "." not in raw and "," not in raw and not pct and int(raw) < 10:
            continue
        out.append((raw + ("%" if pct else ""), _norm(raw)))
    return out


def finalize(raw: str, src: dict, plan: list, question: str = "", off_scope: list | None = None):
    """Validate citations and figures, convert [S#] -> [Company, p.N]. Pure function (tested offline).

    `off_scope`: optional [(company_label, compiled_regex)] for companies that must not appear."""
    used, invalid, unsupported = [], [], []
    q_figures = source_figures(question)
    lines_out = []

    def repl(m):
        sid = m.group(1)
        if sid in src:
            if sid not in used:
                used.append(sid)
            return f'[{src[sid]["company"]}, p.{src[sid]["page"]}]'
        invalid.append(sid)
        return ""

    lines = raw.replace("**", "").split("\n")
    cited_per_line = [[s for s in dict.fromkeys(re.findall(r"\[(S\d+)\]", ln)) if s in src] for ln in lines]
    answer_cited = list(dict.fromkeys(s for c in cited_per_line for s in c))
    for ln, cited in zip(lines, cited_per_line):
        # figures must appear in a source cited on the same line; an uncited line may rely on the answer's cited sources
        pool = set().union(*(source_figures(src[s]["text"]) for s in (cited or answer_cited))) if (cited or answer_cited) else set()
        bad = [shown for shown, norm in claimed_figures(ln) if norm not in pool and norm not in q_figures]
        text = re.sub(r"\[(S\d+)\]", repl, ln)
        if bad:
            unsupported += [{"figure": b, "claim": text.strip()[:200]} for b in bad]
            text = text.rstrip() + f"  [unverified figure: {', '.join(bad)}]"
        lines_out.append(text)

    text = "\n".join(lines_out).strip()
    off = [name for name, rx in (off_scope or []) if rx.search(text)]
    if off:
        text += f"\n[Warning: mentions {', '.join(off)}, which is outside this question's scope.]"
    not_found = "not found in the provided documents" in text.lower()
    grounded = (bool(used) or (not_found and not claimed_figures(raw))) and not unsupported and not off
    sources = [{"label": f'{src[s]["company"]}, p.{src[s]["page"]}', "filename": src[s]["filename"],
                "snippet": src[s]["text"][:500], "score": src[s]["score"]} for s in used]
    return {"answer": text, "plan": plan, "sources": sources, "invalid_citations": invalid,
            "grounded": grounded, "unsupported": unsupported, "off_scope": off}


# ---------- agent ----------
def _history_text(history, n=4):
    h = (history or [])[-n:]
    return "\n".join(f'{m["role"]}: {m["content"][:400]}' for m in h) or "(none)"


def _empty(answer, scope=()):
    return {"answer": answer, "plan": [], "sources": [], "invalid_citations": [], "grounded": False,
            "unsupported": [], "off_scope": [], "scope": list(scope)}


def answer(question: str, doc_ids: list, history: list | None = None):
    if not doc_ids:
        return _empty("No documents in this session. Add a document first.")
    scope_ids, missing = resolve_scope(question, doc_ids, history)
    if missing:
        return _empty(f"{', '.join(missing)} is not among this workspace's indexed documents, so I cannot answer "
                      "from it. Upload or attach that filing (Documents page) and ask again.")
    docs = {d["id"]: d for d in (db.get_document(i) for i in doc_ids) if d}
    scope_names = [_label(docs[i]) for i in scope_ids if i in docs]
    scope_txt = ", ".join(scope_names) or "all documents"

    plan = llm.generate_json(PLAN_PROMPT.format(history=_history_text(history), scope=scope_txt, q=question),
                             PLAN_SYSTEM, default=None)
    plan = [p for p in plan if isinstance(p, str)][:4] if isinstance(plan, list) and plan else [question]

    per_doc = len(scope_ids) <= 5
    queries = list(dict.fromkeys([question] + plan))
    hits = document_agent.retrieve_many(queries, scope_ids, k=3 if per_doc else 5, per_doc=per_doc)
    hits = [h for h in hits if h["doc_id"] in scope_ids]            # defence in depth: never cite out-of-scope filings
    hits = document_agent.fit_hits(hits, scope_ids, config.RESEARCH_MAX_SOURCES)
    src = {f"S{i + 1}": h for i, h in enumerate(hits)}
    sources_txt = "\n\n".join(f'[{sid}] {h["company"]}, page {h["page"]}\n{h["text"]}' for sid, h in src.items())

    raw = llm.generate(ANS_PROMPT.format(q=question, scope=scope_txt, plan="; ".join(plan), sources=sources_txt),
                       ANS_SYSTEM)
    off_scope = [(_label(d), re.compile("|".join(rf"\b{re.escape(a)}\b" for a in aliases(d)), re.I))
                 for i, d in docs.items() if i not in scope_ids]
    res = finalize(raw, src, plan, question, off_scope)
    res["scope"] = scope_names
    return res
