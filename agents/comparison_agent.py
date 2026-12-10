"""Comparison Agent: side-by-side benchmarking built ONLY from verified extracted metrics."""
import pandas as pd

import db
import llm
from agents.extraction_agent import comparable, period_year, unit_info, unit_label

ABSOLUTE = ["Revenue", "Operating Profit", "EBITDA", "Net Profit", "EPS", "Total Assets", "Total Equity",
            "Total Debt", "Cash and Cash Equivalents", "Operating Cash Flow", "Free Cash Flow", "Employee Count"]
RATIOS = {"Net Margin %": True, "Operating Margin %": True, "Return on Equity %": True,
          "Debt-to-Equity": False, "Current Ratio": True, "Interest Coverage": True}   # name -> higher_is_better
ORDER = ABSOLUTE + list(RATIOS)

SYSTEM = """You are a peer-benchmarking analyst. Use ONLY the table provided. Do not use outside
knowledge. Absolute figures may be in different currencies/units, so compare absolute values only
when units match; ratios are always comparable. Plain text, no markdown, 4-6 sentences."""


def labels_for(docs):
    names = [d["company"] for d in docs]
    return {d["id"]: (d["company"] if names.count(d["company"]) == 1 else f'{d["company"]} ({d["id"][:4]})')
            for d in docs}


def latest_metrics(doc_id):
    """Latest-period verified value per metric for one document."""
    rows = [m for m in db.get_metrics(doc_id) if m["verified"] and m["value_num"] is not None]
    latest = {}
    for r in rows:
        cur = latest.get(r["name"])
        if cur is None or period_year(r["period"]) > period_year(cur["period"]):
            latest[r["name"]] = r
    return latest


def _verified_by_period(doc_id):
    """{metric: {period: row}} of verified rows (a computed row never overrides an extracted one)."""
    out = {}
    for r in db.get_metrics(doc_id):
        if r["verified"] and r["value_num"] is not None:
            d = out.setdefault(r["name"], {})
            if r["period"] not in d or r["source"] != "computed":
                d[r["period"]] = r
    return out


def _unit_group(rows):
    """Largest set of rows (label -> row) whose units are mutually comparable, plus the rest.
    Returns (group, excluded) where group maps label -> (row, info)."""
    infos = {lab: (r, unit_info(r["unit"])) for lab, r in rows.items()}
    best = []
    for lab, (r, info) in infos.items():
        grp = [l for l, (_, i2) in infos.items() if comparable(info, i2)]
        if len(grp) > len(best):
            best = grp
    return {l: infos[l] for l in best}, [l for l in infos if l not in best]


def _target_scale(group):
    """Display scale = the most common scale in the group (smaller one on a tie)."""
    counts = {}
    for _, info in group.values():
        counts[(info["scale"], info["scale_word"])] = counts.get((info["scale"], info["scale_word"]), 0) + 1
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0][0]))[0][0]


def build_comparison(doc_ids):
    """Like-for-like comparison of verified metrics.

    For every metric: pick ONE reporting period (the most recent period reported by at least two companies),
    drop values in another currency/kind, convert the rest to one scale. Companies that lack a comparable
    value get NaN and a note. Returns dict(df, units, winners, period_of, unit_of, comparable, notes)."""
    docs = [d for d in (db.get_document(i) for i in doc_ids) if d]
    lab = labels_for(docs)
    per = {d["id"]: _verified_by_period(d["id"]) for d in docs}
    data = {lab[d["id"]]: {} for d in docs}
    units, period_of, unit_of, comp, notes = {}, {}, {}, set(), []
    for name in ORDER:
        have = {lab[d["id"]]: per[d["id"]][name] for d in docs if name in per[d["id"]]}
        if not have:
            continue
        counts = {}
        for periods in have.values():
            for p in periods:
                counts[p] = counts.get(p, 0) + 1
        shared = [p for p in counts if counts[p] >= 2]
        target = max(shared or counts, key=lambda p: (period_year(p), counts[p]))   # newest period >= 2 companies report
        if shared or len(have) == 1:
            rows = {l: ps[target] for l, ps in have.items() if target in ps}
            for l in have:
                if l not in rows:
                    notes.append(f"{name}: {l} has no verified value for {target}; left blank.")
            period_of[name] = target
        else:     # no period is shared: show each company's latest, but never treat the row as comparable
            rows = {l: ps[max(ps, key=period_year)] for l, ps in have.items()}
            period_of[name] = None
            diff_periods = ", ".join(f"{l} {r['period']}" for l, r in rows.items())
            notes.append(f"{name}: companies report different periods ({diff_periods}); not compared.")
        group, excluded = _unit_group(rows)
        if excluded:
            notes.append(f"{name}: {', '.join(excluded)} use a different unit/currency than {', '.join(group)}; "
                         "shown in the table but not compared.")
        tscale, tword = _target_scale(group)
        kind = next(iter(group.values()))[1]
        tlabel = unit_label(kind["kind"], kind["currency"], tword) if kind["kind"] in ("money", "per_share") \
            else unit_label(kind["kind"])
        unit_of[name] = tlabel
        for l, r in rows.items():
            if l in group:
                info = group[l][1]
                v = r["value_num"] * info["scale"] / tscale if info["kind"] == "money" else r["value_num"]
                data[l][name] = round(v, 6)
                units.setdefault(name, {})[l] = f"{tlabel} ({r['period']})"
            else:                       # incompatible: keep the native value and unit, visibly separate
                data[l][name] = r["value_num"]
                units.setdefault(name, {})[l] = f"{r['unit']} ({r['period']}) - not comparable"
        if len(group) >= 2 and period_of[name] is not None:
            comp.add(name)
    df = pd.DataFrame(data).reindex([m for m in ORDER if any(m in c for c in data.values())])
    winners = {}
    for name, hib in RATIOS.items():
        if name in comp and name in df.index:
            ok = [l for l in df.columns if "not comparable" not in units.get(name, {}).get(l, "")]
            s = df.loc[name, ok].dropna()
            if len(s) >= 2:
                winners[name] = s.idxmax() if hib else s.idxmin()
    return {"df": df, "units": units, "winners": winners, "period_of": period_of, "unit_of": unit_of,
            "comparable": comp, "notes": notes}


def build_table(doc_ids):
    """Returns (DataFrame indexed by metric, units dict, winners dict)."""
    c = build_comparison(doc_ids)
    return c["df"], c["units"], c["winners"]


def chart_frame(doc_ids, metrics):
    """Bar-chart data taken from the SAME comparison table: only metrics that are comparable across the
    selected companies, with one shared unit (so one axis is valid). Index = metric, columns = companies."""
    c = build_comparison(doc_ids)
    keep = [m for m in metrics if m in c["comparable"] and m in c["df"].index]
    if len({c["unit_of"][m] for m in keep}) > 1:          # never put different units on one axis
        keep = [m for m in keep if c["unit_of"][m] == c["unit_of"][keep[0]]]
    return c["df"].loc[keep], (c["unit_of"][keep[0]] if keep else "")


def trend_frame(doc_ids, metric):
    """One metric across reporting periods (oldest -> newest) for every company whose values share a unit.
    Returns (DataFrame index=period, columns=company, unit label, notes)."""
    docs = [d for d in (db.get_document(i) for i in doc_ids) if d]
    lab = labels_for(docs)
    rows = {}
    for d in docs:
        for p, r in _verified_by_period(d["id"]).get(metric, {}).items():
            rows.setdefault(lab[d["id"]], {})[p] = r
    if not rows:
        return pd.DataFrame(), "", []
    firsts = {l: next(iter(ps.values())) for l, ps in rows.items()}
    group, excluded = _unit_group(firsts)
    notes = [f"{l} reports {metric} in a different unit/currency; left out of the chart." for l in excluded]
    if not group:
        return pd.DataFrame(), "", notes
    tscale, tword = _target_scale(group)
    kind = next(iter(group.values()))[1]
    tlabel = unit_label(kind["kind"], kind["currency"], tword) if kind["kind"] in ("money", "per_share") \
        else unit_label(kind["kind"])
    data = {}
    for l in group:
        col = {}
        for p, r in rows[l].items():
            info = unit_info(r["unit"])
            if not comparable(info, group[l][1]):
                notes.append(f"{l} {p}: unit changed within the document; left out.")
                continue
            col[p] = round(r["value_num"] * info["scale"] / tscale if info["kind"] == "money" else r["value_num"], 6)
        data[l] = col
    df = pd.DataFrame(data)
    df = df.reindex(sorted(df.index, key=period_year))
    return df, tlabel, notes


def table_markdown(df, units):
    lines = ["| Metric | " + " | ".join(df.columns) + " |", "|---|" + "---|" * len(df.columns)]
    for name, row in df.iterrows():
        cells = []
        for col in df.columns:
            v = row[col]
            cells.append("n/a" if pd.isna(v) else f"{v:,.2f} {units.get(name, {}).get(col, '')}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def commentary(doc_ids):
    comp = build_comparison(doc_ids)
    df, units, winners = comp["df"], comp["units"], comp["winners"]
    if df.shape[1] < 2 or df.empty:
        return "Need at least two analysed companies with extracted metrics to compare."
    md = table_markdown(df, units)
    if comp["notes"]:
        md += "\n\nCaveats (do not compare across these): " + " ".join(comp["notes"])
    best = "; ".join(f"best {k}: {v}" for k, v in winners.items())
    return llm.generate(f"TABLE:\n{md}\n\nComputed leaders: {best}\n\nWrite the peer comparison.", SYSTEM).strip()
