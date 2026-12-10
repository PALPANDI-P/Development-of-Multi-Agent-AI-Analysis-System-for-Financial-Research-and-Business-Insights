"""Red Flag Agent: automatic anomaly detection.

Two complementary detectors
- RULES on verified metrics (YoY declines, margin compression, leverage, liquidity, cash quality)
- TEXT SCAN of the filing (auditor qualifications, going concern, litigation, restatements...)
  where every flag must carry a verbatim quote that is verified against the source excerpt.
"""
import re

import db
import llm
from agents import document_agent
from agents.extraction_agent import (comparable, norm_text, period_year, quote_in_source, to_base,
                                     unit_info)

SCAN_QUERIES = {
    "Auditor qualification": "auditor's report qualified opinion adverse opinion disclaimer emphasis of matter basis for qualified opinion",
    "Going concern": "material uncertainty related to going concern substantial doubt ability to continue",
    "Litigation & contingencies": "contingent liabilities litigation claims tax disputes pending legal proceedings",
    "Related-party": "related party transactions loans advances to promoter entities",
    "Restatement": "restatement of previously issued financial statements prior period error correction",
    "Impairment / write-offs": "impairment of goodwill write-off exceptional items one-time charge",
    "Governance": "resignation of auditor director chief financial officer key managerial personnel",
    "Internal controls": "material weakness internal control over financial reporting deficiency",
}

SYSTEM = """You are a forensic financial analyst. Use ONLY the numbered excerpts.
Report a red flag ONLY if an excerpt explicitly shows a problem. Routine disclosures and clean
statements (e.g. an unmodified audit opinion) are NOT red flags. Never speculate."""

PROMPT = """Review the excerpts and list genuine red flags. Return a JSON array (empty [] if none).
Each item: {{"category": "<one of: {cats}>", "severity": "low|medium|high",
"description": "<one factual sentence>", "chunk": "<excerpt id like C2>",
"quote": "<verbatim text from that excerpt, max 200 chars>"}}

EXCERPTS:
{context}
"""


def _ev(m):
    """One line of evidence for a metric row: value, unit, period, page and the source text."""
    src = f' - "{m["quote"][:110]}"' if m.get("source") != "computed" and m.get("quote") else \
        (f' - {m["quote"]}' if m.get("quote") else "")
    return f'{m["name"]} {m["period"]}: {m["value"]} {m["unit"]} (p.{m["page"]}){src}'.replace("  ", " ")


def _flag(cat, sev, desc, *refs):
    refs = [r for r in refs if r]
    return {"category": cat, "severity": sev, "description": desc,
            "page": refs[0]["page"] if refs else None, "quote": " | ".join(_ev(r) for r in refs),
            "verified": 1, "source": "rule"}


def rule_flags(metrics: list):
    """Pure function over VERIFIED metrics -> list of flags (unit-tested offline).

    Every flag cites the verified metric rows it was computed from. Comparisons across periods are made only
    between consecutive fiscal years in compatible units; nothing is inferred from missing or unverified data."""
    by = {}
    for m in metrics:
        if m["verified"] and m["value_num"] is not None:
            by.setdefault(m["name"], {})[m["period"]] = m
    flags = []

    def pair(name):
        """(current, previous) rows for consecutive fiscal years in comparable units, else (None, None)."""
        d = by.get(name, {})
        ps = sorted(d, key=period_year, reverse=True)
        if len(ps) < 2 or period_year(ps[0]) - period_year(ps[1]) != 1:
            return None, None
        cur, prev = d[ps[0]], d[ps[1]]
        return (cur, prev) if comparable(unit_info(cur["unit"]), unit_info(prev["unit"])) else (None, None)

    def val(m):
        return to_base(m["value_num"], unit_info(m["unit"]))

    def pct_change(cur, prev):
        return None if not val(prev) else (val(cur) - val(prev)) / abs(val(prev)) * 100

    def latest(name):
        d = by.get(name, {})
        return d[max(d, key=period_year)] if d else None

    def same_period_pair(a_name, b_name):
        """Rows of two metrics for the latest period they share, if their units are comparable."""
        da, db_ = by.get(a_name, {}), by.get(b_name, {})
        shared = set(da) & set(db_)
        if not shared:
            return None, None
        p = max(shared, key=period_year)
        a, b = da[p], db_[p]
        return (a, b) if comparable(unit_info(a["unit"]), unit_info(b["unit"])) else (None, None)

    # --- profitability ---
    cur, prev = pair("Revenue")
    if cur:
        ch = pct_change(cur, prev)
        if ch is not None and ch < 0:
            flags.append(_flag("Falling revenue", "high" if ch < -10 else "medium",
                               f"Revenue fell {abs(ch):.1f}% from {prev['period']} to {cur['period']}.", cur, prev))
    cur, prev = pair("Net Profit")
    if cur:
        ch = pct_change(cur, prev)
        if ch is not None and prev["value_num"] > 0 and ch <= -15:
            flags.append(_flag("Falling profit", "high" if ch <= -30 else "medium",
                               f"Net profit fell {abs(ch):.1f}% from {prev['period']} to {cur['period']}.", cur, prev))
    for p, m in by.get("Net Profit", {}).items():
        if m["value_num"] < 0:
            flags.append(_flag("Net loss", "high", f"Net loss reported for {p}.", m))
    cur, prev = pair("Operating Profit")
    if cur:
        ch = pct_change(cur, prev)
        if ch is not None and prev["value_num"] > 0 and ch <= -20:
            flags.append(_flag("Falling operating profit", "high" if ch <= -40 else "medium",
                               f"Operating profit fell {abs(ch):.1f}% from {prev['period']} to {cur['period']}.", cur, prev))
    op = latest("Operating Profit")
    if op and op["value_num"] < 0:
        flags.append(_flag("Operating loss", "high", f"Operating loss reported for {op['period']}.", op))
    for name in ("Net Margin %", "Operating Margin %"):
        cur, prev = pair(name)
        if cur:
            drop = prev["value_num"] - cur["value_num"]
            if drop >= 2:
                flags.append(_flag("Margin compression", "high" if drop >= 5 else "medium",
                                   f"{name[:-2]} fell {drop:.1f} pp ({prev['value_num']:.1f}% -> {cur['value_num']:.1f}%).", cur, prev))

    # --- debt, solvency, liquidity ---
    cur, prev = pair("Total Debt")
    if cur:
        ch = pct_change(cur, prev)
        if ch is not None and ch >= 20:
            flags.append(_flag("Rising debt", "high" if ch >= 50 else "medium",
                               f"Total debt rose {ch:.1f}% from {prev['period']} to {cur['period']}.", cur, prev))
    m = latest("Debt-to-Equity")
    if m and m["value_num"] > 1.5:
        flags.append(_flag("High leverage", "high" if m["value_num"] > 3 else "medium",
                           f"Debt-to-equity is {m['value_num']:.2f}x in {m['period']}.", m))
    m = latest("Current Ratio")
    if m and m["value_num"] < 1:
        flags.append(_flag("Liquidity risk", "high" if m["value_num"] < 0.7 else "medium",
                           f"Current ratio is {m['value_num']:.2f} in {m['period']} (below 1).", m))
    m = latest("Interest Coverage")
    if m and m["value_num"] < 3:
        flags.append(_flag("Weak interest coverage", "high" if m["value_num"] < 1.5 else "medium",
                           f"Operating profit covers interest only {m['value_num']:.2f}x in {m['period']}.", m))
    eq = latest("Total Equity")
    if eq and eq["value_num"] < 0:
        flags.append(_flag("Negative equity", "high", f"Total equity is negative in {eq['period']}.", eq))
    ta, tl = same_period_pair("Total Assets", "Total Liabilities")
    if ta and val(tl) > val(ta) > 0:
        flags.append(_flag("Liabilities exceed assets", "high",
                           f"Total liabilities exceed total assets in {ta['period']}.", tl, ta))

    # --- cash flow ---
    ocf = latest("Operating Cash Flow")
    if ocf:
        if ocf["value_num"] < 0:
            flags.append(_flag("Negative operating cash flow", "high",
                               f"Operating cash flow was negative in {ocf['period']}.", ocf))
        np_p = by.get("Net Profit", {}).get(ocf["period"])
        if np_p and comparable(unit_info(np_p["unit"]), unit_info(ocf["unit"])) and np_p["value_num"] > 0 \
                and 0 <= val(ocf) < 0.5 * val(np_p):
            flags.append(_flag("Earnings quality", "medium",
                               f"Operating cash flow is under half of net profit in {ocf['period']}.", ocf, np_p))
    fcf = latest("Free Cash Flow")
    if fcf and fcf["value_num"] < 0 and not (ocf and ocf["value_num"] < 0):
        flags.append(_flag("Negative free cash flow", "medium",
                           f"Free cash flow was negative in {fcf['period']} (capital spending exceeds operating cash flow).", fcf))
    cur, prev = pair("Cash and Cash Equivalents")
    if cur:
        ch = pct_change(cur, prev)
        if ch is not None and ch <= -30:
            flags.append(_flag("Cash decline", "medium",
                               f"Cash fell {abs(ch):.1f}% from {prev['period']} to {cur['period']}.", cur, prev))
    return flags


# text evidence required per category, and wording that means "no problem" or "only a possibility"
EVIDENCE = {
    "Auditor qualification": r"qualified (?:opinion|conclusion)|adverse opinion|disclaimer of opinion|emphasis of matter|basis for qualified",
    "Going concern": r"going concern|substantial doubt",
    "Litigation & contingencies": r"litigation|lawsuit|legal proceeding|\bclaims?\b|contingent liabilit|dispute|penalt|investigation|subpoena",
    "Related-party": r"related[- ]part(?:y|ies)",
    "Restatement": r"restate|prior[- ]period error|correction of (?:an )?error",
    "Impairment / write-offs": r"impairment|write[- ]?off|written off|exceptional",
    "Governance": r"resign|stepped down|removal|ceased to be|vacat",
    "Internal controls": r"material weakness|significant deficienc|ineffective|not effective",
}
SERIOUS = {"Auditor qualification", "Going concern", "Restatement", "Internal controls"}
CLEAN = re.compile(r"\b(?:no|not|without|never|none|did not|has not|have not|nor)\b[^.]{0,50}"
                   r"(?:material weakness|going concern|restate|qualif|adverse|impairment|significant deficienc|substantial doubt)"
                   r"|unqualified|unmodified|clean opinion|present fairly|(?:was|were|is|are) effective|did not identify"
                   r"|no (?:substantial doubt|material)", re.I)
HYPOTHETICAL = re.compile(r"\b(?:may|might|could|would|if we|if our|potential(?:ly)?|risk that|no assurance|cannot assure)\b", re.I)


def accept_text_flag(category: str, quote: str) -> bool:
    """A model-proposed text flag must be on-topic, not a clean/negated statement and (for serious
    categories) not merely hypothetical risk-factor language."""
    ev = EVIDENCE.get(category)
    if not ev or not re.search(ev, quote, re.I):
        return False
    if CLEAN.search(quote):
        return False
    return not (category in SERIOUS and HYPOTHETICAL.search(quote))


def text_flags(doc_id: str):
    hits = document_agent.fit_hits(
        document_agent.retrieve_many(list(SCAN_QUERIES.values()), [doc_id], k=2), [doc_id], 16)
    if not hits:
        return []
    ctx_map = {f"C{i + 1}": h for i, h in enumerate(hits)}
    context = "\n\n".join(f"[{cid}] (page {h['page']})\n{h['text']}" for cid, h in ctx_map.items())
    items = llm.generate_json(PROMPT.format(cats=" | ".join(SCAN_QUERIES), context=context),
                              SYSTEM, default=[]) or []
    out, seen = [], set()
    for it in items if isinstance(items, list) else []:
        if not isinstance(it, dict):
            continue
        quote, cat = str(it.get("quote", "")), it.get("category")
        cited = ctx_map.get(str(it.get("chunk", "")).strip())
        # the quote must really be in an excerpt (the cited one first); small models often cite the wrong id
        hit = next((h for h in ([cited] if cited else []) + hits if quote_in_source(quote, h["text"])), None)
        if not hit or len(norm_text(quote)) < 8 or not accept_text_flag(cat, quote):
            continue    # drop anything we cannot verify against the source
        key = (cat, norm_text(quote)[:60])
        if key in seen:
            continue
        seen.add(key)
        sev = it.get("severity") if it.get("severity") in ("low", "medium", "high") else "medium"
        if cat not in SERIOUS and sev == "high":
            sev = "medium"
        out.append({"category": cat, "severity": sev, "description": it.get("description", ""),
                    "page": hit["page"], "quote": quote, "verified": 1, "source": "llm"})
    return out


def run(doc_id: str, progress=None):
    say = progress or (lambda m: None)
    say("Red Flag Agent: rule checks on metrics...")
    flags = rule_flags(db.get_metrics(doc_id))
    say("Red Flag Agent: scanning text for auditor/legal/governance issues...")
    try:
        flags += text_flags(doc_id)
    except Exception as e:
        say(f"  ! text scan failed: {e}")
    db.replace_flags(doc_id, flags)
    say(f"Red Flag Agent: {len(flags)} flags")
    return flags


def refresh_rule_flags(doc_id: str):
    """Recompute rule-based flags from the stored verified metrics; keeps text-scan (LLM) flags untouched."""
    keep = [f for f in db.get_flags(doc_id) if f["source"] != "rule"]
    flags = keep + rule_flags(db.get_metrics(doc_id))
    db.replace_flags(doc_id, flags)
    return flags
