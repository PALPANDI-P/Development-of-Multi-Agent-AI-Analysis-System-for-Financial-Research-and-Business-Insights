"""Extraction Agent: pulls key financial metrics from an indexed document.

Faithfulness safeguards
1. The LLM only sees retrieved excerpts. Its answer is a CLAIM, never trusted as such.
2. Each claim is VERIFIED in code against the document text itself, independent of how well the
   model copied its quote: the printed number must occur as a whole number token in an excerpt,
   directly next to a label for that metric (not another row), in the right reporting-period column,
   with a unit/scale confirmed by the text. The stored quote is re-cut from the document, and the
   page is the page where the number really is. Anything else stays "unverified" with the reason.
3. A deterministic statement-table scanner supplements the LLM (small local models miss rows).
4. Ratios are COMPUTED in Python from verified numbers of the same period and compatible units.
"""
import difflib
import re
import unicodedata
from collections import namedtuple

import db
import llm
from agents import document_agent

METRIC_GROUPS = {
    "Income statement": [
        ("Revenue", "total revenue from operations net sales revenues"),
        ("Operating Profit", "operating profit EBIT profit from operations operating income income from operations"),
        ("EBITDA", "EBITDA earnings before interest tax depreciation amortisation"),
        ("Net Profit", "net profit profit for the year attributable to owners of the company net income"),
        ("EPS", "basic earnings per share net income per share diluted"),
        ("Interest Expense", "finance costs interest expense"),
    ],
    "Balance sheet": [
        ("Total Assets", "total assets consolidated balance sheet"),
        ("Total Equity", "total equity shareholders funds net worth total shareholders equity stockholders equity"),
        ("Total Liabilities", "total liabilities"),
        ("Total Debt", "borrowings total debt loans total borrowings"),
        ("Cash and Cash Equivalents", "cash and cash equivalents"),
        ("Current Assets", "total current assets"),
        ("Current Liabilities", "total current liabilities"),
    ],
    "Cash flow": [
        ("Operating Cash Flow", "net cash generated from operating activities net cash provided by operating activities"),
        ("Capital Expenditure", "purchase of property plant and equipment capital expenditure purchases related to property and equipment"),
        ("Free Cash Flow", "free cash flow"),
    ],
    "Other KPIs": [
        ("Operating Margin %", "operating margin percentage of revenue"),
        ("Return on Equity %", "return on equity ROE"),
        ("Dividend per Share", "dividend per share"),
        ("Employee Count", "number of employees headcount"),
    ],
}
ALL_METRICS = [m for g in METRIC_GROUPS.values() for m, _ in g]

SYSTEM = """You are a meticulous financial data extraction engine.
Use ONLY the numbered excerpts provided. Never use outside knowledge, never estimate,
never calculate. If a figure is not explicitly printed in the excerpts, omit it."""

PROMPT = """Extract these metrics: {names}

For each metric return the CURRENT period and, if shown, the PREVIOUS period.
Return a JSON array. Each item:
{{"metric": "<exact name from the list>", "period": "<e.g. FY2024>", "value": "<number exactly as printed>",
  "value_num": <number without commas>, "unit": "<e.g. INR crore, USD million, %, per share, count>",
  "chunk": "<excerpt id such as C3>", "quote": "<verbatim text copied from that excerpt, max 200 chars, containing the number>"}}

Prefer CONSOLIDATED figures. Negative numbers (brackets) must be negative in value_num.

EXCERPTS:
{context}
"""


# ---------- helpers ----------
def norm_text(t: str) -> str:
    return re.sub(r"\s+", " ", (t or "").lower()).strip()


def norm_period(p: str) -> str:
    """'FY24', '2023-24', 'March 31, 2024', 'Year ended 31 March 2024' -> 'FY2024'."""
    p = str(p or "")
    m = re.search(r"(20\d\d)\s*[-–/]\s*(\d{2,4})", p)
    if m:
        end = m.group(2)
        return f"FY{m.group(1)[:2] + end}" if len(end) == 2 else f"FY{end}"
    m = re.search(r"FY\s*'?(\d{2,4})", p, flags=re.I)
    if m:
        y = m.group(1)
        return f"FY20{y}" if len(y) == 2 else f"FY{y}"
    years = re.findall(r"(?<!\d)((?:19|20)\d\d)(?!\d)", p)
    return f"FY{years[-1]}" if years else (p.strip() or "N/A")


def period_year(p: str) -> int:
    m = re.search(r"(\d{4})", p or "")
    return int(m.group(1)) if m else 0


# ---------- numbers ----------
# whole-number tokens; also Indian grouping (1,53,670). Never matches inside a longer number.
NUM_RE = re.compile(r"(?<![\w.,/])(\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?![\w])")


def norm_num(raw: str) -> str:
    n = str(raw).replace(",", "")
    return (n.rstrip("0").rstrip(".") if "." in n else n.lstrip("0")) or "0"


def parse_number(value):
    """'(3,236)' -> -3236.0 ; '$ 130,497' -> 130497.0 ; '62.4%' -> 62.4 ; unparseable -> None."""
    s = str(value if value is not None else "").strip()
    m = NUM_RE.search(s.replace("\u2212", "-"))
    if not m:
        return None
    num = float(m.group(1).replace(",", ""))
    before = s[:m.start()]
    neg = ("(" in before and ")" in s[m.end():]) or bool(re.search(r"[-\u2013\u2212]\s*$", before))
    return -num if neg else num


def number_tokens(text: str):
    return [(norm_num(m.group(1)), m.start(), m.end()) for m in NUM_RE.finditer(text or "")]


def canon(t: str) -> str:
    """Normalise PDF text for comparison: ligatures, curly quotes, dashes, dot leaders, whitespace."""
    t = unicodedata.normalize("NFKC", t or "").lower()
    t = t.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    t = re.sub(r"[\u2010-\u2015\u2212]", "-", t)
    t = re.sub(r"(?:\s?\.){3,}", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _words(t: str):
    return re.findall(r"[a-z]+|\d+(?:[.,]\d+)*", canon(t))


def quote_in_source(quote: str, text: str, threshold: float = 0.9) -> bool:
    """True if the quote is in the text (exactly after normalisation, or >= threshold of its tokens in order)."""
    q = canon(quote)
    if len(q) < 3:
        return False
    if q in canon(text):
        return True
    qt, st = _words(quote), _words(text)
    if len(qt) < 6:
        return False
    blocks = difflib.SequenceMatcher(None, qt, st, autojunk=False).get_matching_blocks()
    return sum(b.size for b in blocks) / len(qt) >= threshold


def verify(row: dict, chunk_text: str) -> bool:
    """Quote-level check: the quote is really in the excerpt and the printed number is a whole token in it."""
    quote = row.get("quote") or ""
    value = parse_number(row.get("value"))
    if value is None or not quote_in_source(quote, chunk_text):
        return False
    return norm_num(abs(value)) in {t for t, _, _ in number_tokens(quote)}


def _to_float(x):
    try:
        return float(str(x).replace(",", ""))
    except Exception:
        return None


# ---------- units ----------
SCALES = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "crore": 1e7, "lakh": 1e5}
_SCALE_WORDS = {"thousand": "thousand", "thousands": "thousand", "k": "thousand", "million": "million",
                "millions": "million", "mn": "million", "mm": "million", "m": "million", "billion": "billion",
                "billions": "billion", "bn": "billion", "b": "billion", "crore": "crore", "crores": "crore",
                "cr": "crore", "lakh": "lakh", "lakhs": "lakh", "lac": "lakh", "lacs": "lakh"}
_CURRENCIES = {"usd": "USD", "us$": "USD", "dollar": "USD", "dollars": "USD", "$": "USD", "inr": "INR",
               "rs": "INR", "rupee": "INR", "rupees": "INR", "\u20b9": "INR", "eur": "EUR", "euro": "EUR",
               "\u20ac": "EUR", "gbp": "GBP", "\u00a3": "GBP", "jpy": "JPY", "\u00a5": "JPY", "cny": "CNY",
               "rmb": "CNY", "aud": "AUD", "cad": "CAD", "chf": "CHF", "sgd": "SGD", "hkd": "HKD", "krw": "KRW"}
PERCENT_METRICS = {"Operating Margin %", "Return on Equity %"}
PER_SHARE_METRICS = {"EPS", "Dividend per Share"}
COUNT_METRICS = {"Employee Count"}
NON_NEGATIVE = {"Revenue", "Total Assets", "Total Liabilities", "Total Debt", "Cash and Cash Equivalents",
                "Current Assets", "Current Liabilities", "Employee Count"}


def metric_kind(name: str) -> str:
    return ("percent" if name in PERCENT_METRICS or name.endswith("%") else "per_share" if name in PER_SHARE_METRICS
            else "count" if name in COUNT_METRICS else "ratio" if name in ("Debt-to-Equity", "Current Ratio")
            else "money")


def unit_info(unit: str) -> dict:
    """Parse a unit string: {'kind','currency','scale_word','scale'}; 'USD million', 'INR crore', '%', 'x', 'count'."""
    u = (unit or "").strip().lower()
    if u in ("%", "percent", "percentage", "pct", "per cent"):
        return {"kind": "percent", "currency": None, "scale_word": None, "scale": 1.0}
    if u in ("x", "times", "ratio"):
        return {"kind": "ratio", "currency": None, "scale_word": None, "scale": 1.0}
    if u in ("count", "employees", "number", "no.", "persons"):
        return {"kind": "count", "currency": None, "scale_word": None, "scale": 1.0}
    toks = re.findall(r"us\$|[a-z]+|[$\u20b9\u20ac\u00a3\u00a5]", u)
    cur = next((_CURRENCIES[t] for t in toks if t in _CURRENCIES), None)
    if "per" in toks and "share" in toks:
        return {"kind": "per_share", "currency": cur, "scale_word": None, "scale": 1.0}
    sw = next((_SCALE_WORDS[t] for t in toks if t in _SCALE_WORDS and (len(t) > 2 or t in ("mn", "mm", "bn", "cr"))), None)
    if sw is None and len(toks) and toks[-1] in ("m", "b", "k"):
        sw = _SCALE_WORDS[toks[-1]]
    if sw is None and cur is None:
        return {"kind": "unknown", "currency": None, "scale_word": None, "scale": 1.0}
    return {"kind": "money", "currency": cur, "scale_word": sw, "scale": SCALES.get(sw, 1.0)}


def unit_label(kind, currency=None, scale_word=None) -> str:
    if kind == "percent":
        return "%"
    if kind in ("ratio", "count"):
        return {"ratio": "x", "count": "count"}[kind]
    if kind == "per_share":
        return f"{currency} per share" if currency else "per share"
    return " ".join(x for x in (currency, scale_word) if x)


def comparable(a: dict, b: dict) -> bool:
    """Parsed units can be compared/divided (after scale conversion): same kind, same currency, scale known for both or neither."""
    if a["kind"] != b["kind"] or a["kind"] == "unknown" or a["currency"] != b["currency"]:
        return False
    return a["kind"] != "money" or (a["scale_word"] is None) == (b["scale_word"] is None)


def to_base(value: float, info: dict) -> float:
    """Value expressed in single currency units (scale applied)."""
    return value * info["scale"] if info["kind"] == "money" else value


def unit_after_number(text: str, end: int):
    m = re.match(r"\s*\(?\s*(thousands?|millions?|billions?|crores?|lakhs?|lacs?)\b", text[end:end + 25], re.I)
    return _SCALE_WORDS.get(m.group(1).lower()) if m else None


_UNIT_NOTE = re.compile(
    r"\(?\s*(?:amounts?\s+|figures\s+)?(?:are\s+)?(?:in|expressed in|stated in|presented in)\s+"
    r"((?:us\s?\$|u\.s\.\s?dollars?|\$|usd|inr|rs\.?|\u20b9|\u20ac|\u00a3|eur|gbp|rupees|dollars)\s*)?"
    r"(thousands?|millions?|billions?|crores?|lakhs?|lacs?)\b", re.I)
_UNIT_NOTE2 = re.compile(r"(\$|\u20b9|rs\.?|usd|inr)\s*(?:in\s+)?(thousands?|millions?|billions?|crores?|lakhs?)\b", re.I)


def detect_unit_note(text: str, before: int | None = None):
    """Scale/currency stated in a table heading like '(In millions, except per share data)'.
    Returns (scale_word, currency|None); with `before`, the last note before that offset wins."""
    text = text or ""
    hits = [m for rx in (_UNIT_NOTE, _UNIT_NOTE2) for m in rx.finditer(text)]
    if before is not None:
        hits = [m for m in hits if m.start() < before] or hits
    if not hits:
        return None, None
    m = max(hits, key=lambda m: m.start()) if before is not None else hits[0]
    sw = _SCALE_WORDS.get(m.group(2).lower())
    sym = (m.group(1) or "").strip().lower().replace(" ", "")
    return sw, _CURRENCIES.get(sym)


def detect_currency(text: str):
    """Currency evidenced by symbols/words in the text (None if absent or ambiguous)."""
    t = text or ""
    found = {c for c, rx in (("USD", r"\$|\busd\b|\bus\$"), ("INR", r"\u20b9|\brs\.?\s|\binr\b|\brupees?\b"),
                             ("EUR", r"\u20ac|\beur\b"), ("GBP", r"\u00a3|\bgbp\b")) if re.search(rx, t, re.I)}
    return next(iter(found)) if len(found) == 1 else None


# ---------- label matching (which row does a number belong to?) ----------
_TOK = re.compile(r"[a-z][a-z&/\-]*|\d[\d,]*(?:\.\d+)?|\n|[^\sa-z\d]")
_SKIP = set("""vs versus from to and or compared against of was were is are at in for stood reached grew rose fell
declined increased decreased approximately about around over under million millions billion billions thousand
thousands crore crores lakh lakhs usd inr eur gbp rs cr mn bn fy year years fiscal ended ending us dollars rupees per
cent percent basis points pp bps up down by a an the totaled totalled amounted reported recorded compared with
decrease increase change changed""".split())
_MODS = (r"(?:(?:we|our|the|its|their|company|group|consolidated|total|net|annual|full-year|fiscal|reported|recorded|"
         r"achieved|generated|delivered|posted|had|has|have|with|and|a|an|basic|diluted)\s+)*")
LABELS = {  # metric -> before-pattern (anchored, after generic modifiers), exclusions, required context
    "Revenue": dict(before=r"(?:operating\s+)?(?:revenues?|net sales|sales|turnover)(?:\s+from operations)?",
                    excl=r"\b(cost|costs|deferred|unearned|growth|per|percent|expense|proceeds)\b"),
    "Operating Profit": dict(before=r"operating\s+(?:income|profit|earnings)(?:\s+from operations)?|(?:income|profit)\s+from operations|ebit",
                             excl=r"\b(margin|expense|per)\b"),
    "EBITDA": dict(before=r"(?:adjusted\s+)?ebitda", excl=r"\bmargin\b"),
    "Net Profit": dict(before=r"(?:income|profit|earnings)(?:\s+for the (?:year|period))?(?:\s+after tax)?"
                              r"(?:\s+attributable to [a-z&/\- ]+)?|profit after tax|pat",
                       excl=r"\b(per|margin|before|comprehensive|operating|gross|interest|other)\b"),
    "EPS": dict(before=r"(?:(?:earnings|income)\s+per\s+(?:common\s+|ordinary\s+)?share(?:\s+basic)?|basic\s+(?:earnings|income)\s+per\s+share|eps|basic)",
                excl=r"\b(dividend|diluted)\b", context=r"per\s+share|earnings per|eps",
                ctx_excl=r"weighted|shares used|number of shares"),
    "Interest Expense": dict(before=r"(?:interest expense|finance costs?|interest cost|interest and finance charges)(?:\s+net)?",
                             excl=r"\b(income|capitalized|capitalised)\b"),
    "Total Assets": dict(before=r"total assets", excl=r"\b(current|other)\b"),
    "Total Equity": dict(before=r"(?:(?:shareholders|stockholders|shareholder|stockholder)s?\s+equity|equity|net worth|shareholders funds)"
                                r"(?:\s+attributable to [a-z&/\- ]+)?", excl=r"\b(liabilities|and)\b"),
    "Total Liabilities": dict(before=r"total liabilities", excl=r"\b(and|current|equity)\b"),
    "Total Debt": dict(before=r"(?:debt|borrowings)", excl=r"\b(long|short|term|current|non|noncurrent)\b"),
    "Cash and Cash Equivalents": dict(before=r"cash and (?:cash )?equivalents(?:\s+at (?:the )?end of (?:the )?(?:year|period))?|cash and bank balances",
                                      excl=r"\b(beginning|restricted|increase|decrease|net change|marketable|securities)\b"),
    "Current Assets": dict(before=r"total current assets", excl=r"\bliabilities\b"),
    "Current Liabilities": dict(before=r"total current liabilities", excl=r"\bassets\b"),
    "Operating Cash Flow": dict(before=r"(?:net\s+)?cash\s+(?:flows?\s+)?(?:(?:provided|generated|used)\s+(?:by|from|in)\s+|from\s+)?(?:used\s+in\s+)?operating activities|cash generated from operations",
                                excl=r"\b(discontinued|investing|financing)\b"),
    "Capital Expenditure": dict(search=r"(?:purchases?|payments?|additions?|acquisitions?|investments?)\s+(?:of |for |related to |to |in )?(?:the )?(?:property|fixed assets|plant|capital assets)|capital expenditures?|capex",
                                excl=r"\b(proceeds|sales?|disposals?|maturities)\b"),
    "Free Cash Flow": dict(before=r"free cash flow", excl=r"\bmargin\b"),
    "Operating Margin %": dict(before=r"(?:operating|ebit|operating (?:income|profit)) margin|operating (?:income|profit) as a percent(?:age)? of (?:total |net )?(?:revenues?|sales)",
                               excl=r"\bgross\b", alt=r"operating (?:income|profit)",
                               alt_context=r"percent(?:age)? of (?:total |net )?(?:revenues?|sales)|% of (?:total |net )?(?:revenues?|sales)"),
    "Return on Equity %": dict(before=r"return on (?:average |total )?(?:(?:shareholders|stockholders)s? )?equity|roe", excl=r""),
    "Dividend per Share": dict(before=r"(?:cash )?dividends?(?:\s+(?:declared|paid))?\s+per\s+(?:common\s+|ordinary\s+)?share", excl=r""),
    "Employee Count": dict(before=r"(?:total\s+)?(?:number of\s+)?(?:employees|headcount|workforce|staff)", adjacent=True,
                           after=r"(?:full-time\s+|total\s+)?(?:employees|team members|staff|associates|people)\b", excl=r""),
}


def _clean_before(text: str) -> str:
    t = unicodedata.normalize("NFKC", text or "").lower()
    t = re.sub(r"(?:\s?\.){3,}", " ", t)                                   # dot leaders
    t = re.sub(r"\((?:loss|losses|used in|used for|deficit|income|expense|net)[a-z ,/]*\)", " ", t)
    t = re.sub(r"\(\d{1,2}\)", " ", t)                                     # footnote markers (1)
    t = t.replace("'", "").replace("\u2019", "")
    return re.sub(r"(?<=[a-z]),", " ", t)


PL = namedtuple("PL", "phrase cells lstart before wrapped left hopped")


def prev_label(text: str, pos: int) -> PL:
    """Row label governing the number at `pos`: nearest preceding words, hopping over numbers, currency
    symbols, units and connectors ('vs', 'of', 'crore'). `left` lists the numeric cells between label and number."""
    before = _clean_before(text[max(0, pos - 4500):pos])
    toks = [(m.group(0), m.start()) for m in _TOK.finditer(before)]
    i, left, hopped = len(toks) - 1, [], []
    while i >= 0:
        t = toks[i][0]
        if t[0].isalpha() and t not in _SKIP:
            break
        if t[0].isalpha():
            hopped.append(t)
        if t[0].isdigit() or t in ("\u2014", "\u2013"):
            left.insert(0, t.rstrip(","))
        i -= 1
    if i < 0:
        return PL("", len(left), 0, before, "", left, hopped)
    j, words = i, []
    while j >= 0 and toks[j][0][0].isalpha() and len(words) < 9:
        words.insert(0, toks[j][0])
        j -= 1
    single, lstart = " ".join(words), toks[j + 1][1]
    wrapped = single                      # a long label may wrap onto a second line, or end in "- basic"
    if j >= 0 and toks[j][0] in ("\n", "-", "\u2013", "\u2014"):
        k, more = j - 1, []
        while k >= 0 and toks[k][0][0].isalpha() and len(more) < 10:
            more.insert(0, toks[k][0])
            k -= 1
        wrapped = " ".join(more + words)
    return PL(single, len(left), lstart, before, wrapped, left, hopped)


def next_label(text: str, end: int) -> str:
    after = _clean_before(text[end:end + 120])
    m = re.match(r"[\s%$()\d.,\-\u2014]*((?:[a-z][a-z\-]*\s?){1,4})", after)
    return m.group(1).strip() if m else ""


def match_label(metric: str, phrase: str, before: str, text: str, end: int, page_text=None, hopped=()):
    """(ok, reason) for an already-computed row label phrase."""
    spec = LABELS.get(metric)
    if spec is None:
        return True, ""
    
    excl = spec.get("excl")
    if spec.get("search"):                                                  # free-text patterns (capex)
        ok = bool(re.search(spec["search"], phrase)) and not (excl and re.search(excl, phrase))
    elif spec.get("before"):
        ok = bool(re.fullmatch(_MODS + "(?:" + spec["before"] + ")", phrase.strip())) and not (excl and re.search(excl, phrase))
        if ok and spec.get("adjacent") and hopped:   # "employees in 38 countries": 38 is not the employee count
            ok = False
    else:
        ok = False
    if ok and spec.get("context") and not re.search(spec["context"], before[-300:]):
        ok = False
    if ok and spec.get("ctx_excl") and re.search(spec["ctx_excl"], before[-200:]):
        ok = False
    if not ok and spec.get("after") and re.match(spec["after"], next_label(text, end)):
        ok = True
    if not ok and spec.get("alt") and re.fullmatch(_MODS + "(?:" + spec["alt"] + ")", phrase.strip()):
        # e.g. a "% of revenue" table where the margin row is simply labelled "Operating income"
        ctx = spec["alt_context"]
        try:
            pt = page_text() if callable(page_text) else (page_text or "")
        except Exception:
            pt = ""
        ok = bool(re.search(ctx, before, re.I) or re.search(ctx, canon(pt), re.I))
    return ok, ("" if ok else f'the number sits next to "{phrase or "no label"}", not a {metric} label')


_HEADING = set("""statements statement of consolidated operations income balance sheets sheet cash flows financial position
annual report millions thousands except per share data in year ended and comprehensive loss assets liabilities
equity current non noncurrent total""".split())


def pl_match(metric: str, pl: PL, text: str, end: int, page_text=None):
    """Match the row label of `pl` to a metric. When the label wraps onto a second line, a bare one-word
    fragment ('income' from '...before income taxes and equity / income') does not count on its own."""
    ok, why = match_label(metric, pl.phrase, pl.before, text, end, page_text, pl.hopped)
    if pl.wrapped != pl.phrase:
        extra = pl.wrapped[:len(pl.wrapped) - len(pl.phrase)].split()
        if ok and len(pl.phrase.split()) == 1 and not set(extra) <= _HEADING:
            ok, why = False, f'"{pl.phrase}" is only the end of the label "{pl.wrapped}"'
        if not ok:
            ok2, _ = match_label(metric, pl.wrapped, pl.before, text, end, page_text, pl.hopped)
            if ok2:
                ok, why = True, ""
    return ok, why


def label_ok(metric: str, text: str, start: int, end: int, page_text=None):
    """(ok, reason, PL)."""
    pl = prev_label(text, start)
    ok, why = pl_match(metric, pl, text, end, page_text)
    return ok, why, pl


# ---------- reporting-period columns ----------
_YEAR = re.compile(r"(?<!\d)((?:19|20)\d\d)(?!\d)")


def header_years(before: str, label_start: int):
    """(years, header_tail): years of the column header that governs the row (nearest run of >=2 distinct
    years before the row label) and the header text that follows the last year (e.g. '$ Change % Change')."""
    ys = [(int(m.group(1)), m.start(), m.end()) for m in _YEAR.finditer(before[:label_start])]
    runs, cur = [], []
    for y in ys:                                   # group years that sit close together (a header line)
        if cur and y[1] - cur[-1][2] > 30:
            runs.append(cur)
            cur = []
        cur.append(y)
    if cur:
        runs.append(cur)
    for run in reversed(runs):
        if len(run) >= 2 and len({y[0] for y in run}) == len(run):
            if label_start - run[-1][2] > 4000:
                return [], ""
            return [y[0] for y in run], before[run[-1][2]:label_start]
    return [], ""


def right_cells(text: str, end: int):
    """Numeric cells that follow a number (same row) before the next word."""
    after = _clean_before(text[end:end + 200])
    out = []
    for m in _TOK.finditer(after):
        t = m.group(0)
        if t[0].isalpha():
            break
        if t[0].isdigit() or t in ("\u2014", "\u2013"):
            out.append(t.rstrip(","))
    return out


def row_cells(text: str, end: int) -> int:
    return len(right_cells(text, end))


def column_check(text: str, start: int, end: int, claimed_year: int, pl: PL):
    """('strong'|'weak'|'fail', reason). 'strong': header and row line up and the value is in the claimed
    year's column. 'fail': it lines up and the value is in ANOTHER year's column. 'weak': cannot be judged."""
    years, tail = header_years(pl.before, pl.lstart)
    if not years or not claimed_year:
        return "weak", ""
    cells = pl.left + ["x"] + right_cells(text, end)
    idx = len(pl.left)
    while len(cells) > len(years) and idx > 0 and re.fullmatch(r"\d{1,2}", cells[0]):   # note-reference column
        cells, idx = cells[1:], idx - 1
    if len(cells) > len(years) and idx < len(years) and re.search(r"change|variance|growth|yoy|increase", tail, re.I):
        cells = cells[:len(years)]                                                    # "$ change / % change" columns
    if len(cells) != len(years) or idx >= len(years):
        return "weak", ""
    col_year = years[idx]
    if col_year != claimed_year:
        return "fail", f"the value is in the FY{col_year} column, not FY{claimed_year}"
    return "strong", ""


# ---------- verifying one claimed metric ----------
def _snippet(text: str, start: int, end: int) -> str:
    seg = text[max(0, start - 120):min(len(text), end + 40)]
    seg = re.sub(r"(?:\s?\.){3,}", " ... ", seg)
    seg = re.sub(r"\s+", " ", seg).strip()
    return seg[:220]


def verify_row(name: str, value, period: str, unit: str, model_quote: str, hits: list, page_text=None,
               context_fn=None) -> dict:
    """Check one claimed metric against the document excerpts `hits` (cited excerpt first).

    `context_fn(hit)` may return the text just before an excerpt (previous passage of the same page) so a
    table header that fell into the previous passage is still seen. Returns
    dict(verified, note, page, quote, unit, value_num, value)."""
    out = dict(verified=0, note="", page=hits[0]["page"] if hits else None, quote=model_quote or "",
               unit=unit or "", value_num=None, value=str(value if value is not None else ""))
    num = parse_number(value)
    if num is None:
        out["note"] = "value is not a number"
        return out
    out["value_num"] = num
    out["value"] = str(value).strip()
    if period in ("", "N/A") or not period_year(period):
        out["note"] = "reporting period not recognised"
        return out
    year = period_year(period)
    target = norm_num(abs(num))
    reasons, strong, weak, wrong_col = [], [], [], []
    for hit in hits:
        try:
            prefix = (context_fn(hit) if context_fn else "") or ""
        except Exception:
            prefix = ""
        full = prefix + ("\n" if prefix else "") + hit["text"]
        off = len(full) - len(hit["text"])
        for tok, s0, e0 in number_tokens(hit["text"]):
            if tok != target:
                continue
            s, e = s0 + off, e0 + off
            ok, why, pl = label_ok(name, full, s, e, page_text)
            if not ok:
                reasons.append(why)
                continue
            status, col_why = column_check(full, s, e, year, pl)
            cand = (hit, full, s, e)
            if status == "fail":
                wrong_col.append(col_why)
            elif status == "strong":
                strong.append(cand)
            else:
                near = {int(y) for y in _YEAR.findall(full[max(0, s - 120):e + 120])}
                single = len(pl.left) + 1 + row_cells(full, e) == 1
                if near and year not in near:
                    reasons.append(f"FY{year} is not the period stated near the number (text says {sorted(near)})")
                elif single or near:
                    weak.append(cand)
                else:
                    reasons.append("the table header showing which column is FY%d was not found next to the number" % year)
    for hit, full, s, e in strong + ([] if wrong_col else weak):
        res = _finish(out, name, num, unit, hit, full, s, e, page_text, model_quote)
        if res["verified"]:
            return res
        reasons.append(res["note"])
    if wrong_col and not strong:
        reasons = list(dict.fromkeys(wrong_col)) + reasons
    out["note"] = ("; ".join(dict.fromkeys(reasons))[:300] or f"{out['value']} is not printed in the retrieved excerpts")
    return out


def _finish(out, name, num, unit, hit, text, s, e, page_text, model_quote):
    res = dict(out, page=hit["page"], value_num=num)
    notes = []
    kind = metric_kind(name)
    if name in NON_NEGATIVE and num < 0:
        res["note"] = f"{name} cannot be negative"
        return res
    if kind == "percent" and abs(num) > 1000:
        res["note"] = "percentage is implausible"
        return res
    if name in COUNT_METRICS and (num != int(num) or num <= 0):
        res["note"] = "employee count must be a positive whole number"
        return res
    u = unit_info(unit)
    if kind == "money":
        try:
            pt = page_text() if callable(page_text) else (page_text or "")
        except Exception:
            pt = ""
        sw, cur_note = detect_unit_note(text, before=s)
        sw = unit_after_number(text, e) or sw
        if sw is None and pt:
            sw, cur_note = detect_unit_note(pt)
        cur = detect_currency(text) or detect_currency(pt) or cur_note
        if sw is None:
            sw = u["scale_word"]
            if sw:
                notes.append("scale taken from the model (not stated in the excerpt)")
        elif u["scale_word"] and u["scale_word"] != sw:
            notes.append(f"unit corrected from {u['scale_word']} to {sw} (table heading)")
        if cur is None:
            cur = u["currency"]
        elif u["currency"] and u["currency"] != cur:
            notes.append(f"currency corrected from {u['currency']} to {cur}")
        if sw is None:
            res["note"] = "unit/scale is not stated near the value"
            return res
        res["unit"] = unit_label("money", cur, sw)
    elif kind == "per_share":
        cur = detect_currency(text) or u["currency"]
        res["unit"] = unit_label("per_share", cur)
    else:
        res["unit"] = unit_label(kind)
    res["verified"] = 1
    quote = model_quote or ""
    if not (quote_in_source(quote, text) and norm_num(abs(num)) in {t for t, _, _ in number_tokens(quote)}):
        quote = _snippet(text, s, e)
        notes.append("quote re-cut from the document")
    res["quote"] = quote
    res["note"] = "; ".join(notes)
    return res


# ---------- deterministic statement scanner (supplements the LLM) ----------
def scan_statement_rows(hits: list, metrics: list, context_fn=None):
    """Rows of financial-statement tables whose label matches a metric and whose columns line up with the
    header years. Returns LLM-style items (chunk id = index into hits) that still go through verify_row."""
    items = []
    wanted = [n for n, _ in metrics if n in LABELS and metric_kind(n) in ("money", "per_share")]
    for ci, hit in enumerate(hits):
        try:
            prefix = (context_fn(hit) if context_fn else "") or ""
        except Exception:
            prefix = ""
        text = prefix + ("\n" if prefix else "") + hit["text"]
        off = len(text) - len(hit["text"])
        for tok, s0, e0 in number_tokens(hit["text"]):
            s = s0 + off
            pl = prev_label(text, s)
            if pl.left or not pl.phrase:                      # only the first cell of a row starts a scan
                continue
            for name in wanted:
                if not pl_match(name, pl, text, s + (e0 - s0))[0]:
                    continue
                years, _ = header_years(pl.before, pl.lstart)
                cell_toks = number_tokens(text[s:s + 200])
                total = 1 + row_cells(text, s + (e0 - s0))
                cell_toks = cell_toks[:total]
                if not years or total != len(years) or len(cell_toks) != total:
                    continue
                for idx, (ctok, cs, ce) in enumerate(cell_toks):
                    raw = text[s + cs:s + ce]
                    neg = text[max(0, s + cs - 1):s + cs] == "(" and text[s + ce:s + ce + 1] == ")"
                    items.append({"metric": name, "period": f"FY{years[idx]}", "value": f"({raw})" if neg else raw,
                                  "unit": "", "chunk": f"C{ci + 1}", "quote": "", "scanned": True})
    return items


def _rows_from_items(items, ctx_map, metrics, page_text_fn=None, context_fn=None):
    rows = []
    names = dict(metrics)
    ordered = list(ctx_map.values())
    for it in items if isinstance(items, list) else []:
        name = it.get("metric")
        if not isinstance(it, dict) or name not in names:
            continue
        cited = ctx_map.get(str(it.get("chunk", "")).strip())
        hits = ([cited] if cited else []) + [h for h in ordered if h is not cited]
        if not hits:
            continue
        period = norm_period(it.get("period"))
        res = verify_row(name, it.get("value"), period, it.get("unit", ""), it.get("quote", ""), hits,
                         (lambda h=hits[0]: page_text_fn(h)) if page_text_fn else None, context_fn)
        rows.append({"name": name, "value": res["value"], "unit": res["unit"], "period": period,
                     "page": res["page"], "quote": res["quote"], "value_num": res["value_num"],
                     "verified": res["verified"], "source": "extracted", "note": res["note"]})
    return rows


# ---------- LLM extraction ----------
def extract_group(doc_id: str, group: str, metrics: list):
    queries = [f"{name} {hint}" for name, hint in metrics]
    hits = document_agent.fit_hits(document_agent.retrieve_many(queries, [doc_id], k=3), [doc_id], 16)
    if not hits:
        return []
    ctx_map = {f"C{i + 1}": h for i, h in enumerate(hits)}
    context = "\n\n".join(f"[{cid}] (page {h['page']})\n{h['text']}" for cid, h in ctx_map.items())
    names = ", ".join(n for n, _ in metrics)
    items = llm.generate_json(PROMPT.format(names=names, context=context), SYSTEM, default=[]) or []
    items = (items if isinstance(items, list) else []) + scan_statement_rows(hits, metrics, document_agent.prev_chunk_text)
    rows = _rows_from_items(items, ctx_map, metrics, lambda h: document_agent.page_text(h.get("doc_id", doc_id), h["page"]),
                            document_agent.prev_chunk_text)
    return rows


def extract_all(doc_id: str, progress=None):
    """Extract all metric groups, one focused LLM request per group.

    One request per group keeps each prompt inside the local model's context window and gives a
    7B model a short list of metrics to look for (local inference has no per-request quota)."""
    say = progress or (lambda msg: None)
    rows = []
    for group, metrics in METRIC_GROUPS.items():
        say(f"Extraction Agent: extracting {group.lower()}...")
        rows += extract_group(doc_id, group, metrics)
    return rows


def dedupe(rows):
    """One row per (metric, period). If verified rows disagree on the value, a value found on clearly more
    pages (>= 2 pages and more than the runner-up) wins; otherwise nothing is guessed: the row stays
    unverified with the conflicting values listed."""
    groups = {}
    for r in rows:
        groups.setdefault((r["name"], r["period"]), []).append(r)
    out = []
    for key, rs in groups.items():
        ver = [r for r in rs if r["verified"] and r["value_num"] is not None]
        if not ver:
            out.append(max(rs, key=lambda r: (r["value_num"] is not None, r.get("note") == "")))
            continue
        by_val = {}
        for r in ver:
            by_val.setdefault(round(r["value_num"], 6), []).append(r)
        if len(by_val) == 1:
            out.append(ver[0])
            continue
        pages = {v: len({r["page"] for r in rr}) for v, rr in by_val.items()}
        ranked = sorted(pages.items(), key=lambda kv: -kv[1])
        if ranked[0][1] >= 2 and ranked[0][1] > ranked[1][1]:
            win = dict(by_val[ranked[0][0]][0])
            others = ", ".join(f"{rr[0]['value']} (p.{rr[0]['page']})" for v, rr in by_val.items() if v != ranked[0][0])
            win["note"] = (win.get("note", "") + "; " if win.get("note") else "") + f"other values found: {others}"
            out.append(win)
        else:
            first = dict(ver[0])
            first["verified"] = 0
            first["note"] = "conflicting values in the document: " + ", ".join(
                f"{rr[0]['value']} (p.{rr[0]['page']})" for rr in by_val.values())
            out.append(first)
    return out


# ---------- deterministic ratios ----------
def _conv(row, target_row):
    """row's value expressed in the scale of target_row (None if the units cannot be compared)."""
    a, b = unit_info(row["unit"]), unit_info(target_row["unit"])
    if not comparable(a, b):
        return None
    return row["value_num"] * a["scale"] / b["scale"]


def compute_ratios(rows):
    """Ratios computed in Python from VERIFIED rows of the same period. Inputs must have compatible units
    (same currency; different scales such as million vs billion are converted)."""
    vals = {(r["name"], r["period"]): r for r in rows if r["verified"] and r["value_num"] is not None
            and r.get("source", "extracted") == "extracted"}
    periods = sorted({p for (_, p) in vals}, key=period_year, reverse=True)
    out = []

    def add(name, period, num, unit, formula, parts):
        out.append({"name": name, "value": f"{num:.2f}", "unit": unit, "period": period,
                    "page": parts[0]["page"], "quote": formula, "value_num": round(num, 4),
                    "verified": 1, "source": "computed", "note": ""})

    def ratio(a, b):
        """a / b with unit conversion, or None."""
        if not a or not b:
            return None
        bv = _conv(b, a)
        return None if not bv else a["value_num"] / bv

    for p in periods:
        g = lambda n: vals.get((n, p))
        rev, np_, op, eq, debt = g("Revenue"), g("Net Profit"), g("Operating Profit"), g("Total Equity"), g("Total Debt")
        ca, cl, ocf = g("Current Assets"), g("Current Liabilities"), g("Operating Cash Flow")
        capex, intr = g("Capital Expenditure"), g("Interest Expense")
        r = ratio(np_, rev)
        if r is not None and rev["value_num"] > 0:
            add("Net Margin %", p, r * 100, "%", "Net Profit / Revenue x 100", [rev, np_])
        r = ratio(op, rev)
        if r is not None and rev["value_num"] > 0 and not g("Operating Margin %"):
            add("Operating Margin %", p, r * 100, "%", "Operating Profit / Revenue x 100", [rev, op])
        r = ratio(debt, eq)
        if r is not None and eq["value_num"] > 0:
            add("Debt-to-Equity", p, r, "x", "Total Debt / Total Equity", [debt, eq])
        r = ratio(ca, cl)
        if r is not None and cl["value_num"] > 0:
            add("Current Ratio", p, r, "x", "Current Assets / Current Liabilities", [ca, cl])
        r = ratio(np_, eq)
        if r is not None and eq["value_num"] > 0 and not g("Return on Equity %"):
            add("Return on Equity %", p, r * 100, "%", "Net Profit / Total Equity x 100 (closing equity)", [np_, eq])
        if op and intr and intr["value_num"]:
            r = ratio(op, dict(intr, value_num=abs(intr["value_num"])))
            if r is not None:
                add("Interest Coverage", p, r, "x", "Operating Profit / |Interest Expense|", [op, intr])
        if ocf and capex and not g("Free Cash Flow"):
            cv = _conv(dict(capex, value_num=abs(capex["value_num"])), ocf)
            if cv is not None:
                add("Free Cash Flow", p, ocf["value_num"] - cv, ocf["unit"],
                    "Operating Cash Flow - |Capital Expenditure|", [ocf, capex])
    return out


def run(doc_id: str, progress=None):
    say = progress or (lambda m: None)
    rows = extract_all(doc_id, progress=say)
    rows = dedupe(rows)
    rows += compute_ratios(rows)
    db.replace_metrics(doc_id, rows)
    ok = sum(r["verified"] for r in rows)
    say(f"Extraction Agent: {len(rows)} metrics ({ok} verified)")
    return rows


# ---------- re-verification of stored metrics (no LLM, nothing is deleted) ----------
def _stored_item_hits(doc_id, row):
    """Candidate excerpts for a stored row: the cited page first, then every passage containing the value."""
    hits, seen = [], set()
    needle = str(row["value"]).strip().strip("()")
    for h in (document_agent.page_chunks(doc_id, row["page"]) if row.get("page") else []) + \
            (document_agent.find_chunks(doc_id, needle) if needle else []):
        if h["id"] not in seen:
            seen.add(h["id"])
            hits.append(h)
    return hits


def reverify(doc_id: str, supplement: bool = True, apply: bool = True, progress=None):
    """Re-check every stored extracted metric against the indexed document with the current verification
    rules, optionally add rows the statement scanner can prove, rebuild computed ratios.

    Never deletes a stored metric: rows that fail become 'unverified' with the reason in `note`.
    Returns dict(rows, changes)."""
    say = progress or (lambda m: None)
    old = db.get_metrics(doc_id)
    stored = [r for r in old if r["source"] == "extracted"]
    new, changes = [], []
    for r in stored:
        hits = _stored_item_hits(doc_id, r)
        period = norm_period(r["period"])
        res = verify_row(r["name"], r["value"], period, r["unit"], r["quote"], hits,
                         (lambda p=r["page"]: document_agent.page_text(doc_id, p)), document_agent.prev_chunk_text) \
            if hits else dict(verified=0, note=f'{r["value"]} is not printed in the indexed document',
                              page=r["page"], quote=r["quote"], unit=r["unit"], value_num=r["value_num"], value=r["value"])
        row = {"name": r["name"], "value": res["value"], "unit": res["unit"], "period": period, "page": res["page"],
               "quote": res["quote"], "value_num": res["value_num"] if res["value_num"] is not None else r["value_num"],
               "verified": res["verified"], "source": "extracted", "note": res["note"]}
        new.append(row)
        if bool(r["verified"]) != bool(res["verified"]):
            changes.append(f'{r["name"]} {period} {r["value"]}: {"verified" if res["verified"] else "UNVERIFIED"}'
                           + (f' ({res["note"]})' if res["note"] and not res["verified"] else ""))
    if supplement:
        say("Scanning financial-statement tables...")
        chunks = document_agent.all_chunks(doc_id)
        ctx = {f"C{i + 1}": h for i, h in enumerate(chunks)}
        metrics = [m for g in METRIC_GROUPS.values() for m in g]
        items = scan_statement_rows(chunks, metrics, document_agent.prev_chunk_text)
        found = _rows_from_items(items, ctx, metrics, lambda h: document_agent.page_text(doc_id, h["page"]),
                                 document_agent.prev_chunk_text)
        have = {(r["name"], r["period"]) for r in new if r["verified"]}
        for r in found:
            if r["verified"] and (r["name"], r["period"]) not in have:
                r["note"] = (r["note"] + "; " if r["note"] else "") + "found by the statement-table scanner"
                new.append(r)
                changes.append(f'{r["name"]} {r["period"]} {r["value"]}: added (verified by scanner)')
    rows = dedupe(new)
    rows += compute_ratios(rows)
    if apply:
        db.replace_metrics(doc_id, rows)
    return {"rows": rows, "changes": changes}
