"""Edge-case tests for the Extraction, Red Flag and Comparison fixes (synthetic text/metrics, no Ollama).

    python -m unittest tests.test_agent_fixes -v
"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
import db, llm
from tests import test_ollama_local as T
from agents import comparison_agent as comp, document_agent, extraction_agent as ex, red_flag_agent as rf


def M(name, period, num, unit="USD million", page=10, verified=1, source="extracted", value=None):
    return dict(name=name, value=value or f"{num:,}", unit=unit, period=period, page=page, quote=f"{name} {num:,}",
                value_num=num, verified=verified, source=source, note="")


def hit(text, page=1, i="d-1"):
    return {"id": i, "text": text, "page": page, "company": "X", "filename": "x.pdf", "doc_id": "d", "score": .9}


class TestNumbersAndQuotes(unittest.TestCase):
    def test_verify_requires_a_whole_number_token(self):
        chunk = "Revenue $ 130,497 $ 60,922"
        self.assertFalse(ex.verify({"quote": chunk, "value": "30"}, chunk))          # substring of 130,497
        self.assertFalse(ex.verify({"quote": chunk, "value": "6092"}, chunk))
        self.assertFalse(ex.verify({"quote": chunk, "value": "13,049"}, chunk))
        self.assertTrue(ex.verify({"quote": chunk, "value": "130,497"}, chunk))
        self.assertTrue(ex.verify({"quote": chunk, "value": "$60,922"}, chunk))

    def test_parse_number(self):
        for raw, exp in [("(3,236)", -3236), ("$ 130,497", 130497), ("62.4%", 62.4), ("1,53,670", 153670),
                         ("-12.5", -12.5), ("\u2212 7", -7), ("n/a", None), ("", None)]:
            self.assertEqual(ex.parse_number(raw), exp, raw)

    def test_quote_matching_tolerates_pdf_noise_but_not_invention(self):
        src = "Net cash provided by operating activities . . . . . . . . . . \n7,709 \n3,041 \n1,667"
        self.assertTrue(ex.quote_in_source("Net cash provided by operating activities . . . . . . . . . . . . . . . . 7,709", src))
        self.assertTrue(ex.quote_in_source("\u201cNet cash provided by operating activities\u201d 7,709", src))
        self.assertTrue(ex.quote_in_source("e\ufb03ciency of operations", "The e\ufb03ciency of operations improved"))   # ligature
        self.assertFalse(ex.quote_in_source("Net cash used in investing activities 9,999 and other items here", src))

    def test_units_parse_and_compare(self):
        a, b, c = ex.unit_info("USD million"), ex.unit_info("$ billions"), ex.unit_info("INR crore")
        self.assertEqual((a["currency"], a["scale"]), ("USD", 1e6))
        self.assertEqual((b["currency"], b["scale"]), ("USD", 1e9))
        self.assertEqual((c["currency"], c["scale"]), ("INR", 1e7))
        self.assertTrue(ex.comparable(a, b))
        self.assertFalse(ex.comparable(a, c))
        self.assertFalse(ex.comparable(a, ex.unit_info("%")))
        self.assertEqual(ex.unit_info("x")["kind"], "ratio")

    def test_dedupe_resolves_or_flags_conflicts(self):
        r = lambda v, p: dict(M("Net Profit", "FY2025", v), page=p)
        win = ex.dedupe([r(4335, 72), r(4335, 73), r(4140, 72)])
        self.assertEqual((win[0]["value_num"], win[0]["verified"]), (4335, 1))
        self.assertIn("4,140", win[0]["note"])
        tie = ex.dedupe([r(4335, 72), r(4140, 73)])
        self.assertEqual(tie[0]["verified"], 0)
        self.assertIn("conflicting", tie[0]["note"])
        keep = ex.dedupe([dict(M("Revenue", "FY2025", 5), verified=0), M("Revenue", "FY2025", 5)])
        self.assertEqual(len(keep), 1)
        self.assertEqual(keep[0]["verified"], 1)


class TestVerifyRowEdgeCases(unittest.TestCase):
    INDIAN = ("Particulars Note Year ended March 31, 2025 March 31, 2024\n(Rs. in crore)\n"
              "Revenue from operations 22 1,53,670 1,46,767\nOther income 23 2,100 1,900\n"
              "Profit for the year 26,248 24,108\n")
    US = ("Consolidated Statements of Income\n(In millions, except per share data)\nYear Ended\nJan 26, 2025\nJan 28, 2024\n"
          "Revenue\n$ \n130,497 \n$ \n60,922 \nCost of revenue\n \n32,639 \n \n16,621 \n")

    def v(self, name, val, period, unit, text):
        return ex.verify_row(name, val, period, unit, "", [hit(text)], lambda: "")

    def test_indian_note_reference_column_is_skipped(self):
        ok = self.v("Revenue", "1,53,670", "FY2025", "INR crore", self.INDIAN)
        self.assertEqual((ok["verified"], ok["unit"]), (1, "INR crore"))
        self.assertEqual(self.v("Revenue", "1,46,767", "FY2024", "INR crore", self.INDIAN)["verified"], 1)
        self.assertEqual(self.v("Revenue", "1,46,767", "FY2025", "INR crore", self.INDIAN)["verified"], 0)
        self.assertEqual(self.v("Net Profit", "26,248", "FY2025", "INR crore", self.INDIAN)["verified"], 1)
        self.assertEqual(self.v("Net Profit", "22", "FY2025", "INR crore", self.INDIAN)["verified"], 0)   # the note number

    def test_unit_is_corrected_from_the_table_heading(self):
        r = self.v("Revenue", "130,497", "FY2025", "USD billion", self.US)
        self.assertEqual((r["verified"], r["unit"]), (1, "USD million"))
        self.assertIn("corrected", r["note"])

    def test_unknown_scale_is_not_verified_but_explained(self):
        r = self.v("Revenue", "500", "FY2025", "", "Our revenue was 500 in fiscal 2025.")
        self.assertEqual(r["verified"], 0)
        self.assertIn("unit", r["note"])

    def test_scale_printed_after_the_number_is_used(self):
        r = self.v("Revenue", "26.2", "FY2025", "", "Total revenue of 26.2 billion in fiscal 2025 grew.")
        self.assertEqual(r["verified"], 1)
        self.assertEqual(r["unit"], "billion")

    def test_negative_brackets_and_expense_rows(self):
        t = "(In millions)\nJan 26, 2025\nJan 28, 2024\nPurchases of property and equipment\n(974) \n(636) \n"
        r = self.v("Capital Expenditure", "(974)", "FY2025", "USD million", t)
        self.assertEqual((r["verified"], r["value_num"]), (1, -974))
        self.assertEqual(self.v("Revenue", "(974)", "FY2025", "USD million", t)["verified"], 0)

    def test_sanity_rules(self):
        t = "In fiscal 2025 total revenue was 5,000 million. Operating margin was 5,000%."
        self.assertEqual(self.v("Operating Margin %", "5,000", "FY2025", "%", t)["verified"], 0)       # implausible
        neg = "(In millions)\nJan 26, 2025\nJan 28, 2024\nTotal assets\n(500) \n(400) \n"
        self.assertEqual(self.v("Total Assets", "(500)", "FY2025", "USD million", neg)["verified"], 0)  # cannot be negative

    def test_employee_count_from_prose_needs_the_right_year_and_whole_number(self):
        t = "As of the end of fiscal year 2025, we had approximately 36,000 employees in 38 countries."
        self.assertEqual(self.v("Employee Count", "36,000", "FY2025", "count", t)["verified"], 1)
        self.assertEqual(self.v("Employee Count", "36,000", "FY2023", "count", t)["verified"], 0)       # other year stated
        self.assertEqual(self.v("Employee Count", "36", "FY2025", "count", t)["verified"], 0)
        self.assertEqual(self.v("Employee Count", "38", "FY2025", "count", t)["verified"], 0)           # countries, not employees

    def test_period_must_be_recognised(self):
        self.assertEqual(self.v("Revenue", "130,497", "current", "USD million", self.US)["verified"], 0)

    def test_header_in_previous_passage_is_used(self):
        body = "Revenue\n$ \n130,497 \n$ \n60,922 \n"
        r = ex.verify_row("Revenue", "60,922", "FY2025", "USD million", "", [hit(body, i="d-5")], lambda: "",
                          lambda h: "(In millions)\nYear Ended\nJan 26, 2025\nJan 28, 2024\n")
        self.assertEqual(r["verified"], 0)                      # prior-year column
        self.assertIn("FY2024 column", r["note"])
        r = ex.verify_row("Revenue", "60,922", "FY2025", "USD million", "", [hit(body, i="d-5")], lambda: "")
        self.assertEqual(r["verified"], 0)                      # no header anywhere -> column cannot be confirmed

    def test_scanner_reads_rows_and_skips_misaligned_ones(self):
        items = ex.scan_statement_rows([hit(self.US)], [("Revenue", ""), ("Net Profit", "")])
        got = {(i["metric"], i["period"], i["value"]) for i in items}
        self.assertEqual(got, {("Revenue", "FY2025", "130,497"), ("Revenue", "FY2024", "60,922")})
        bad = self.US.replace("Revenue\n$ \n130,497 \n$ \n60,922", "Revenue\n$ \n130,497 \n$ \n60,922 \n$ \n999")
        self.assertEqual(ex.scan_statement_rows([hit(bad)], [("Revenue", "")]), [])

    def test_ratios_convert_scales_and_refuse_mixed_currencies(self):
        rows = [M("Revenue", "FY2025", 2, "USD billion"), M("Net Profit", "FY2025", 500, "USD million"),
                M("Operating Profit", "FY2025", 400, "INR crore")]
        got = {r["name"]: r["value_num"] for r in ex.compute_ratios(rows)}
        self.assertEqual(got["Net Margin %"], 25.0)                 # 500 million / 2 billion
        self.assertNotIn("Operating Margin %", got)                 # INR crore vs USD: not computed

    def test_free_cash_flow_converts_units(self):
        rows = [M("Operating Cash Flow", "FY2025", 1.5, "USD billion"), M("Capital Expenditure", "FY2025", -300, "USD million", value="(300)")]
        fcf = {r["name"]: r for r in ex.compute_ratios(rows)}["Free Cash Flow"]
        self.assertAlmostEqual(fcf["value_num"], 1.2)
        self.assertEqual(fcf["unit"], "USD billion")

    def test_extract_group_end_to_end_with_sloppy_model_output(self):
        """A small model: wrong chunk id, mangled quote, wrong value_num - the document still decides."""
        h = hit(self.US, page=144, i="d-7")
        saved = (document_agent.page_text, document_agent.prev_chunk_text)
        document_agent.retrieve_many = lambda *a, **k: [h]
        document_agent.page_text = lambda *a, **k: ""
        document_agent.prev_chunk_text = lambda *a, **k: ""
        items = [{"metric": "Revenue", "period": "Fiscal 2025", "value": "130,497", "value_num": 1, "unit": "$ millions",
                  "chunk": "C9", "quote": "Revenue $130,497 (garbled quote)"},
                 {"metric": "Revenue", "period": "FY2023", "value": "999,999", "unit": "USD million", "chunk": "C1", "quote": "Revenue 999,999"}]
        llm.generate_json = lambda *a, **k: items
        try:
            rows = ex.extract_group("d", "Income statement", ex.METRIC_GROUPS["Income statement"])
        finally:
            document_agent.retrieve_many = T._REAL["retrieve_many"]
            document_agent.page_text, document_agent.prev_chunk_text = saved
            llm.generate_json = T._REAL["generate_json"]
        got = {(r["name"], r["period"]): r for r in rows}
        good = got[("Revenue", "FY2025")]
        self.assertEqual((good["verified"], good["value_num"], good["unit"], good["page"]), (1, 130497.0, "USD million", 144))
        self.assertIn("130,497", good["quote"])
        self.assertEqual(got[("Revenue", "FY2023")]["verified"], 0)


class TestRedFlagRules(unittest.TestCase):
    def cats(self, rows):
        return {f["category"]: f for f in rf.rule_flags(rows)}

    def test_each_indicator(self):
        rows = [M("Operating Profit", "FY2025", -50), M("Operating Profit", "FY2024", 100),
                M("Interest Coverage", "FY2025", 1.2, "x", source="computed"),
                M("Total Equity", "FY2025", -10), M("Total Assets", "FY2025", 100), M("Total Liabilities", "FY2025", 130),
                M("Free Cash Flow", "FY2025", -40), M("Operating Cash Flow", "FY2025", 10), M("Net Profit", "FY2025", 100),
                M("Cash and Cash Equivalents", "FY2025", 50), M("Cash and Cash Equivalents", "FY2024", 100)]
        c = self.cats(rows)
        for k in ("Operating loss", "Falling operating profit", "Weak interest coverage", "Negative equity",
                  "Liabilities exceed assets", "Negative free cash flow", "Earnings quality", "Cash decline"):
            self.assertIn(k, c, k)
        self.assertEqual(c["Weak interest coverage"]["severity"], "high")
        self.assertIn("p.10", c["Liabilities exceed assets"]["quote"])            # evidence cites page and metrics
        self.assertIn("Total liabilities".lower(), c["Liabilities exceed assets"]["quote"].lower())

    def test_percent_changes_are_computed_correctly(self):
        c = self.cats([M("Revenue", "FY2025", 800), M("Revenue", "FY2024", 1000)])
        self.assertIn("20.0%", c["Falling revenue"]["description"])
        self.assertEqual(c["Falling revenue"]["severity"], "high")

    def test_units_are_converted_not_compared_raw(self):
        # 1.2 USD billion vs 1,000 USD million is +20% growth: no flag; a naive 1.2 vs 1000 would say -99.9%
        self.assertEqual(self.cats([M("Revenue", "FY2025", 1.2, "USD billion"), M("Revenue", "FY2024", 1000)]), {})

    def test_incompatible_units_or_gaps_produce_no_flag(self):
        self.assertEqual(self.cats([M("Revenue", "FY2025", 1, "INR crore"), M("Revenue", "FY2024", 1000, "USD million")]), {})
        self.assertEqual(self.cats([M("Revenue", "FY2025", 100), M("Revenue", "FY2023", 1000)]), {})   # FY2024 missing

    def test_no_flags_from_unverified_or_missing_data(self):
        rows = [M("Revenue", "FY2025", 1), M("Revenue", "FY2024", 1000), M("Net Profit", "FY2025", -5)]
        self.assertEqual(rf.rule_flags([dict(r, verified=0) for r in rows]), {} or [])
        self.assertEqual(rf.rule_flags([]), [])
        self.assertEqual(rf.rule_flags([M("Revenue", "FY2025", 5)]), [])

    def test_margin_and_profit_not_flagged_when_improving(self):
        rows = [M("Net Margin %", "FY2025", 20, "%", source="computed"), M("Net Margin %", "FY2024", 10, "%", source="computed"),
                M("Net Profit", "FY2025", 200), M("Net Profit", "FY2024", 100), M("Current Ratio", "FY2025", 1.0, "x", source="computed")]
        self.assertEqual(self.cats(rows), {})


class TestTextFlags(unittest.TestCase):
    def run_flags(self, text, items):
        h = hit(text, page=7)
        document_agent.retrieve_many = lambda *a, **k: [h]
        llm.generate_json = lambda *a, **k: items
        try:
            return rf.text_flags("d")
        finally:
            document_agent.retrieve_many = T._REAL["retrieve_many"]
            llm.generate_json = T._REAL["generate_json"]

    def item(self, cat, quote, sev="high", chunk="C1"):
        return {"category": cat, "severity": sev, "description": "d", "chunk": chunk, "quote": quote}

    def test_real_problem_is_flagged_even_if_model_cites_wrong_chunk(self):
        text = "The auditors have issued a qualified opinion on the recoverability of trade receivables."
        out = self.run_flags(text, [self.item("Auditor qualification", "issued a qualified opinion on the recoverability", chunk="C9")])
        self.assertEqual([(f["category"], f["page"], f["source"]) for f in out], [("Auditor qualification", 7, "llm")])

    def test_clean_negated_or_hypothetical_language_is_not_a_flag(self):
        cases = [("Going concern", "Management has not identified any material uncertainty related to going concern."),
                 ("Internal controls", "We did not identify any material weakness in internal control over financial reporting."),
                 ("Auditor qualification", "The auditor issued an unmodified opinion; the statements present fairly the position."),
                 ("Internal controls", "If we identify a material weakness in the future our stock price could fall."),
                 ("Going concern", "Events could raise substantial doubt about our ability to continue as a going concern.")]
        for cat, q in cases:
            self.assertEqual(self.run_flags(q + " More text here.", [self.item(cat, q)]), [], q)

    def test_off_topic_unknown_and_invented_flags_dropped_severity_clamped_duplicates_merged(self):
        text = "Pending litigation with a customer over contract claims is described in note 31 to the statements."
        q = "Pending litigation with a customer over contract claims"
        out = self.run_flags(text, [self.item("Litigation & contingencies", q, "high"), self.item("Litigation & contingencies", q, "high"),
                                    self.item("Going concern", q), self.item("Made-up category", q),
                                    self.item("Litigation & contingencies", "this sentence does not exist in the filing at all")])
        self.assertEqual([(f["category"], f["severity"]) for f in out], [("Litigation & contingencies", "medium")])


class TestComparisonEdgeCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._old_db = config.DB_PATH
        config.DB_PATH = Path(tempfile.mkdtemp()) / "fixes.db"
        db.init_db()

    @classmethod
    def tearDownClass(cls):
        config.DB_PATH = cls._old_db

    def add(self, key, company, rows):
        did = f"cmp-{key}"
        if not db.get_document(did):
            db.add_document(dict(id=did, filename=f"{company}.pdf", company=company, file_hash=did, n_pages=5,
                                 n_chunks=5, is_seed=0, status="analyzed"))
        db.replace_metrics(did, rows)
        return did

    def test_scale_conversion_currency_exclusion_and_period_alignment(self):
        a = self.add("a", "AlphaCo", [M("Revenue", "FY2025", 2, "USD billion"), M("Revenue", "FY2024", 1.5, "USD billion"),
                                      M("Net Margin %", "FY2025", 20, "%", source="computed"), M("Total Assets", "FY2025", 9, "USD billion")])
        b = self.add("b", "BetaCo", [M("Revenue", "FY2025", 900, "USD million"), M("Revenue", "FY2024", 800, "USD million"),
                                     M("Net Margin %", "FY2025", 25, "%", source="computed"), M("Total Assets", "FY2025", 800000, "INR crore")])
        c3 = self.add("c", "GammaCo", [M("Revenue", "FY2024", 700, "USD million"), M("Net Margin %", "FY2024", 99, "%", source="computed")])
        res = comp.build_comparison([a, b])
        df = res["df"]
        self.assertEqual(res["unit_of"]["Revenue"], "USD million")                 # most common scale
        self.assertEqual((df.loc["Revenue", "AlphaCo"], df.loc["Revenue", "BetaCo"]), (2000, 900))     # billion converted
        self.assertEqual(res["winners"]["Net Margin %"], "BetaCo")
        self.assertIn("Total Assets", df.index)
        self.assertNotIn("Total Assets", res["comparable"])                        # INR vs USD: shown, not compared
        self.assertIn("not comparable", res["units"]["Total Assets"]["BetaCo"])
        self.assertTrue(any("Total Assets" in n and "different unit" in n for n in res["notes"]))
        frame, unit = comp.chart_frame([a, b], ["Net Margin %", "Total Assets", "Revenue"])
        self.assertEqual(list(frame.index), ["Revenue", "Net Margin %"] if unit == "" else list(frame.index))
        self.assertNotIn("Total Assets", frame.index)
        # three companies: FY2025 is reported by two of them, so it is the shared period; Gamma is left blank
        res3 = comp.build_comparison([a, b, c3])
        self.assertEqual(res3["period_of"]["Revenue"], "FY2025")
        self.assertTrue(res3["df"].loc["Revenue", "GammaCo"] != res3["df"].loc["Revenue", "GammaCo"])   # NaN
        self.assertEqual(res3["winners"]["Net Margin %"], "BetaCo")                # Gamma's FY2024 99% is not used

    def test_no_shared_period_means_no_comparison(self):
        a = self.add("p", "PastCo", [M("Revenue", "FY2023", 100), M("Net Margin %", "FY2023", 30, "%", source="computed")])
        b = self.add("q", "NowCo", [M("Revenue", "FY2025", 900), M("Net Margin %", "FY2025", 10, "%", source="computed")])
        res = comp.build_comparison([a, b])
        self.assertNotIn("Net Margin %", res["winners"])
        self.assertNotIn("Revenue", res["comparable"])
        self.assertTrue(any("different periods" in n for n in res["notes"]))
        self.assertEqual(comp.chart_frame([a, b], ["Net Margin %"])[0].shape[0], 0)

    def test_trend_is_ordered_and_unit_consistent(self):
        a = self.add("t1", "TrendA", [M("Revenue", "FY2025", 3), M("Revenue", "FY2023", 1), M("Revenue", "FY2024", 2)])
        b = self.add("t2", "TrendB", [M("Revenue", "FY2024", 5, "USD billion"), M("Revenue", "FY2025", 6, "USD billion")])
        c = self.add("t3", "TrendC", [M("Revenue", "FY2025", 7, "INR crore")])
        df, unit, notes = comp.trend_frame([a, b, c], "Revenue")
        self.assertEqual(list(df.index), ["FY2023", "FY2024", "FY2025"])
        self.assertEqual(unit, "USD million")
        self.assertEqual(list(df["TrendB"].dropna()), [5000, 6000])                # billions converted to millions
        self.assertNotIn("TrendC", df.columns)
        self.assertTrue(any("TrendC" in n for n in notes))

    def test_table_rows_and_chart_rows_are_identical(self):
        a = self.add("m1", "MarginA", [M("Net Margin %", "FY2025", 12.5, "%", source="computed"), M("Operating Margin %", "FY2025", 20, "%")])
        b = self.add("m2", "MarginB", [M("Net Margin %", "FY2025", 7.5, "%", source="computed"), M("Operating Margin %", "FY2025", 15, "%")])
        df, units, win = comp.build_table([a, b])
        frame, unit = comp.chart_frame([a, b], ["Net Margin %", "Operating Margin %"])
        self.assertEqual(unit, "%")
        self.assertTrue(frame.equals(df.loc[["Net Margin %", "Operating Margin %"]]))
        self.assertEqual(win, {"Net Margin %": "MarginA", "Operating Margin %": "MarginA"})


if __name__ == "__main__":
    unittest.main()
