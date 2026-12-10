"""Tests against the user's REAL documents (NVIDIA 2025 annual report, AMD annual report).

The fixture tests/fixtures/real_docs.json holds the actual indexed passages of the key pages of both reports
plus the metric rows that were stored in the database before the fixes. Expected values below are the figures
printed in the PDFs (checked independently with pdftotext). No Ollama needed.

    python -m unittest tests.test_real_documents -v
"""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config, db
from tests import test_ollama_local as T          # installs a ChromaDB stand-in only if chromadb is missing
import llm
from agents import comparison_agent as comp, document_agent, extraction_agent as ex, red_flag_agent as rf

FIX = json.loads((Path(__file__).parent / "fixtures" / "real_docs.json").read_text())
EXPECTED = {   # (metric, period) -> value printed in the PDF (USD million unless per share)
    "nvidia": {("Revenue", "FY2025"): 130497, ("Revenue", "FY2024"): 60922, ("Revenue", "FY2023"): 26974,
               ("Net Profit", "FY2025"): 72880, ("Net Profit", "FY2024"): 29760, ("Net Profit", "FY2023"): 4368,
               ("Operating Profit", "FY2025"): 81453, ("Operating Profit", "FY2024"): 32972,
               ("Total Assets", "FY2025"): 111601, ("Total Assets", "FY2024"): 65728,
               ("Total Equity", "FY2025"): 79327, ("Total Equity", "FY2024"): 42978,
               ("Total Liabilities", "FY2025"): 32274, ("Cash and Cash Equivalents", "FY2025"): 8589,
               ("Operating Cash Flow", "FY2025"): 64089, ("Operating Cash Flow", "FY2024"): 28090,
               ("Capital Expenditure", "FY2025"): -3236, ("EPS", "FY2025"): 2.97, ("EPS", "FY2024"): 1.21},
    "amd": {("Revenue", "FY2025"): 34639, ("Revenue", "FY2024"): 25785, ("Revenue", "FY2023"): 22680,
            ("Net Profit", "FY2025"): 4335, ("Net Profit", "FY2024"): 1641, ("Net Profit", "FY2023"): 854,
            ("Operating Profit", "FY2025"): 3694, ("Operating Profit", "FY2024"): 1900,
            ("Operating Cash Flow", "FY2025"): 7709, ("Operating Cash Flow", "FY2024"): 3041,
            ("Capital Expenditure", "FY2025"): -974, ("EPS", "FY2025"): 2.67, ("EPS", "FY2024"): 1.01},
}


def _vec(cid):
    d = hashlib.md5(cid.encode()).digest()
    return [1.0] + [b / 255 for b in d[:7]]


class RealDocs(unittest.TestCase):
    def setUp(self):
        llm.generate_json = T._REAL["generate_json"]
        document_agent.retrieve_many = T._REAL["retrieve_many"]
        self.old = {k: getattr(config, k) for k in ("DB_PATH", "CHROMA_DIR", "SEED_DIR", "UPLOAD_DIR", "DATA_DIR")}
        root = Path(tempfile.mkdtemp())
        config.DB_PATH, config.CHROMA_DIR, config.DATA_DIR = root / "app.db", root / "chroma", root
        config.SEED_DIR, config.UPLOAD_DIR = root / "seed", root / "uploads"
        for d in (config.CHROMA_DIR, config.SEED_DIR, config.UPLOAD_DIR):
            d.mkdir()
        document_agent._chroma_collection = None
        document_agent._dims_checked.clear()
        db.init_db()
        self.id = {}
        for d in FIX["docs"]:
            self.id[d["key"]] = d["id"]
            db.add_document(dict(id=d["id"], filename=d["filename"], company=d["company"], file_hash=d["file_hash"],
                                 n_pages=d["n_pages"], n_chunks=d["n_chunks"], is_seed=0, status="analyzed"))
        col = document_agent._collection()
        rows = FIX["chunks"]
        col.add(ids=[c["id"] for c in rows], embeddings=[_vec(c["id"]) for c in rows],
                documents=[c["text"] for c in rows],
                metadatas=[{"doc_id": self.id[c["doc"]], "company": c["company"], "filename": c["filename"],
                            "page": c["page"]} for c in rows])
        # the metrics exactly as they were stored before the fixes (old logic)
        for key, did in self.id.items():
            db.replace_metrics(did, [dict(r, quote=r["quote"]) for r in FIX["stored_metrics"] if r["doc"] == key])

    def tearDown(self):
        for k, v in self.old.items():
            setattr(config, k, v)

    def verified(self, key):
        return {(r["name"], r["period"]): r for r in db.get_metrics(self.id[key]) if r["verified"]}


class TestExtractionOnRealDocs(RealDocs):
    def test_previously_rejected_valid_rows_are_now_verified(self):
        amd_old = {(r["name"], r["period"]): r["verified"] for r in db.get_metrics(self.id["amd"])}
        self.assertEqual(amd_old[("Operating Cash Flow", "FY2025")], 0)       # rejected by the old verbatim-quote rule
        ex.reverify(self.id["amd"], supplement=False)
        new = {(r["name"], r["period"]): r for r in db.get_metrics(self.id["amd"])}
        self.assertEqual(new[("Operating Cash Flow", "FY2025")]["verified"], 1)
        self.assertEqual(new[("Operating Cash Flow", "FY2024")]["verified"], 1)
        self.assertEqual(new[("Operating Cash Flow", "FY2025")]["unit"], "USD million")
        self.assertEqual(new[("Operating Cash Flow", "FY2025")]["page"], 76)

    def test_every_stored_row_is_kept_and_valid_ones_verified(self):
        before = {k: len(db.get_metrics(self.id[k])) for k in self.id}
        for k in self.id:
            ex.reverify(self.id[k], supplement=False)
            stored = [r for r in FIX["stored_metrics"] if r["doc"] == k and r["source"] == "extracted"]
            after = {(r["name"], r["period"]): r for r in db.get_metrics(self.id[k]) if r["source"] == "extracted"}
            self.assertEqual(len(after), len(stored))                          # nothing deleted
            self.assertTrue(all(r["verified"] for r in after.values()), [k for k, r in after.items() if not r["verified"]])
        self.assertGreater(before["nvidia"], 0)

    def test_scanner_finds_every_expected_figure_and_nothing_contradicts_the_pdf(self):
        for key, expected in EXPECTED.items():
            ex.reverify(self.id[key], supplement=True)
            got = self.verified(key)
            for (name, period), value in expected.items():
                self.assertIn((name, period), got, f"{key} {name} {period} missing")
                self.assertAlmostEqual(got[(name, period)]["value_num"], value, msg=f"{key} {name} {period}")
            for (name, period), r in got.items():                              # no verified value may contradict the PDF
                if (name, period) in expected:
                    self.assertAlmostEqual(r["value_num"], expected[(name, period)])

    def test_verified_rows_carry_real_page_unit_and_source_quote(self):
        ex.reverify(self.id["nvidia"], supplement=True)
        rev = self.verified("nvidia")[("Revenue", "FY2025")]
        self.assertIn(rev["page"], (130, 144, 171, 172))                        # a page where the figure really is
        self.assertEqual(rev["unit"], "USD million")
        self.assertIn("130,497", rev["quote"])
        text = " ".join(c["text"] for c in FIX["chunks"] if c["id"].startswith(self.id["nvidia"]))
        self.assertIn(ex.canon(rev["quote"]), ex.canon(text))                   # the stored quote is real document text

    def test_computed_ratios_use_only_verified_inputs_and_match_hand_calculation(self):
        ex.reverify(self.id["nvidia"], supplement=True)
        rows = {(r["name"], r["period"]): r for r in db.get_metrics(self.id["nvidia"])}
        self.assertAlmostEqual(rows[("Net Margin %", "FY2025")]["value_num"], 72880 / 130497 * 100, places=2)
        self.assertAlmostEqual(rows[("Current Ratio", "FY2025")]["value_num"], 80126 / 18047, places=2)
        self.assertAlmostEqual(rows[("Free Cash Flow", "FY2025")]["value_num"], 64089 - 3236, places=2)
        self.assertAlmostEqual(rows[("Interest Coverage", "FY2025")]["value_num"], 81453 / 247, places=1)
        self.assertTrue(all(r["verified"] for r in rows.values() if r["source"] == "computed"))

    def hits_with(self, key, needle):
        return [c for c in document_agent.all_chunks(self.id[key]) if needle in c["text"]]

    def test_wrong_claims_are_rejected(self):
        wrong = [("Revenue", "32,639", "FY2025", "nvidia"),          # cost of revenue
                 ("Revenue", "60,922", "FY2025", "nvidia"),          # prior-year column
                 ("Net Profit", "130,497", "FY2025", "nvidia"),      # revenue number
                 ("Total Assets", "65,728", "FY2025", "nvidia"),     # prior-year balance
                 ("Operating Profit", "97,858", "FY2025", "nvidia"),  # gross profit
                 ("Net Profit", "72,880", "FY2024", "nvidia"),       # current value filed under prior year
                 ("Operating Cash Flow", "3,041", "FY2025", "amd"),
                 ("Revenue", "30", "FY2025", "nvidia"),              # substring of 130,497
                 ("Net Profit", "4,140", "FY2025", "amd"),           # income before tax (wrapped label)
                 ("Revenue", "131,000", "FY2025", "nvidia")]         # not in the document
        for name, val, period, key in wrong:
            hits = self.hits_with(key, val) or document_agent.all_chunks(self.id[key])[:3]
            r = ex.verify_row(name, val, period, "USD million", "", hits, lambda: "", document_agent.prev_chunk_text)
            self.assertEqual(r["verified"], 0, f"{name} {val} {period} must not verify ({r['note']})")
            self.assertTrue(r["note"], "a rejection must explain itself")

    def test_company_data_is_never_mixed(self):
        r = ex.verify_row("Revenue", "34,639", "FY2025", "USD million", "",
                          document_agent.all_chunks(self.id["nvidia"]), lambda: "", document_agent.prev_chunk_text)
        self.assertEqual(r["verified"], 0)


class TestRedFlagsOnRealMetrics(RealDocs):
    def metrics(self, key):
        ex.reverify(self.id[key], supplement=True)
        return db.get_metrics(self.id[key])

    def test_healthy_real_companies_get_no_false_flags(self):
        for key in self.id:
            self.assertEqual(rf.rule_flags(self.metrics(key)), [], key)

    def test_flags_fire_from_real_metrics_when_the_trend_reverses(self):
        rows = self.metrics("nvidia")
        swap = {"FY2025": "FY2024", "FY2024": "FY2025"}
        rev = [dict(r, period=swap.get(r["period"], r["period"])) for r in rows if r["period"] in swap and r["verified"]]
        flags = {f["category"]: f for f in rf.rule_flags(rev)}
        by = {(r["name"], r["period"]): r["value_num"] for r in rev}
        drop = (by[("Revenue", "FY2025")] - by[("Revenue", "FY2024")]) / by[("Revenue", "FY2024")] * 100
        self.assertLess(drop, -10)
        for cat in ("Falling revenue", "Falling profit", "Falling operating profit", "Margin compression"):
            self.assertIn(cat, flags, cat)
        self.assertEqual(flags["Falling revenue"]["severity"], "high")
        self.assertIn(f"{abs(drop):.1f}%", flags["Falling revenue"]["description"])
        ev = flags["Falling revenue"]["quote"]                                   # evidence: both periods, values, pages
        self.assertIn("FY2025", ev); self.assertIn("FY2024", ev); self.assertIn("p.", ev)
        self.assertEqual(flags["Falling revenue"]["source"], "rule")

    def test_unverified_metrics_never_produce_flags(self):
        rows = [dict(r, verified=0) for r in self.metrics("nvidia")]
        self.assertEqual(rf.rule_flags(rows), [])

    def test_refresh_keeps_text_flags(self):
        did = self.id["amd"]
        db.replace_flags(did, [dict(category="Going concern", severity="high", description="d", page=5,
                                    quote="q", verified=1, source="llm"),
                               dict(category="Old rule", severity="low", description="stale", page=1,
                                    quote="", verified=1, source="rule")])
        ex.reverify(did, supplement=True)
        rf.refresh_rule_flags(did)
        cats = [f["category"] for f in db.get_flags(did)]
        self.assertEqual(cats, ["Going concern"])                              # stale rule flag removed, text flag kept


class TestComparisonOnRealDocs(RealDocs):
    def setUp(self):
        super().setUp()
        for k in self.id:
            ex.reverify(self.id[k], supplement=True)
        self.ids = [self.id["nvidia"], self.id["amd"]]

    def test_table_values_come_from_verified_metrics_for_one_shared_period(self):
        c = comp.build_comparison(self.ids)
        df = c["df"]
        self.assertEqual(c["period_of"]["Revenue"], "FY2025")
        self.assertEqual(df.loc["Revenue", "Nvidia"], 130497)
        self.assertEqual(df.loc["Revenue", "Amd"], 34639)
        self.assertEqual(c["unit_of"]["Revenue"], "USD million")
        self.assertIn("(FY2025)", c["units"]["Revenue"]["Nvidia"])
        for name in df.index:                           # every cell equals a verified DB value of that period
            for lab, did in (("Nvidia", self.id["nvidia"]), ("Amd", self.id["amd"])):
                v = df.loc[name, lab]
                if v == v:
                    period = c["period_of"][name]
                    stored = [r["value_num"] for r in db.get_metrics(did) if r["name"] == name and r["period"] == period and r["verified"]]
                    self.assertIn(v, stored, f"{name} {lab}")

    def test_winners_are_computed_from_comparable_ratios_only(self):
        c = comp.build_comparison(self.ids)
        df = c["df"]
        for name, leader in c["winners"].items():
            s = df.loc[name].dropna()
            self.assertEqual(leader, s.idxmax() if comp.RATIOS[name] else s.idxmin(), name)
        self.assertNotIn("Revenue", c["winners"])       # absolute figures never get a 'winner'

    def test_chart_frames_equal_the_table(self):
        c = comp.build_comparison(self.ids)
        frame, unit = comp.chart_frame(self.ids, ["Net Margin %", "Operating Margin %", "Return on Equity %", "Current Ratio"])
        self.assertEqual(unit, "%")
        self.assertNotIn("Current Ratio", frame.index)                              # different unit: never on the % axis
        for name in frame.index:
            self.assertEqual(list(frame.loc[name]), list(c["df"].loc[name]))
        nm = frame.loc["Net Margin %"]
        self.assertAlmostEqual(nm["Nvidia"], 72880 / 130497 * 100, places=2)
        self.assertAlmostEqual(nm["Amd"], 4335 / 34639 * 100, places=2)

    def test_trend_is_oldest_to_newest_and_uses_one_unit(self):
        df, unit, notes = comp.trend_frame(self.ids, "Revenue")
        self.assertEqual(list(df.index), ["FY2023", "FY2024", "FY2025"])
        self.assertEqual(unit, "USD million")
        self.assertEqual(list(df["Nvidia"]), [26974, 60922, 130497])
        self.assertEqual(list(df["Amd"]), [22680, 25785, 34639])


if __name__ == "__main__":
    unittest.main()
