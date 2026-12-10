"""Local-stack tests against a FAKE Ollama HTTP server (no Ollama, no network, no GPU needed).

    python -m unittest tests.test_ollama_local -v

They exercise the real HTTP client in llm.py, embedding prefixes/dimensions, re-indexing, retrieval,
all agents and the PDF report. If chromadb is not installed an in-memory stand-in is used; with the real
chromadb installed (normal case after `pip install -r requirements.txt`) the real one is used.
These tests cannot judge the quality of real Qwen / nomic output - use scripts/e2e_check.py for that.
"""
import hashlib
import json
import math
import re
import sys
import tempfile
import threading
import types
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config, db, llm, orchestrator
from agents import (comparison_agent, document_agent, extraction_agent, red_flag_agent,
                    report_agent, research_agent)

# test_offline.py monkey-patches these module attributes; remember the real ones.
_REAL = {"generate_json": llm.generate_json, "retrieve_many": document_agent.retrieve_many}

try:
    import chromadb  # noqa: F401
    REAL_CHROMA = True
except ImportError:                      # minimal stand-in so the pipeline can still be tested
    REAL_CHROMA = False
    _STORES = {}

    class _Col:
        def __init__(self, name, metadata):
            self.name, self.metadata, self.rows = name, metadata, {}

        def count(self):
            return len(self.rows)

        def add(self, ids, embeddings, documents, metadatas):
            for e in embeddings:
                for r in self.rows.values():
                    if len(r["e"]) != len(e):
                        raise ValueError("Collection expecting embedding with dimension mismatch")
            for i, e, d, m in zip(ids, embeddings, documents, metadatas):
                self.rows[i] = {"e": list(e), "d": d, "m": m}

        @staticmethod
        def _match(m, where):
            if not where:
                return True
            if "$and" in where:
                return all(_Col._match(m, w) for w in where["$and"])
            (k, v), = where.items()
            return m[k] in v["$in"] if isinstance(v, dict) else m[k] == v

        def get(self, ids=None, where=None, where_document=None, limit=None, include=None):
            sel = [i for i, r in self.rows.items()
                   if (ids is None or i in ids) and self._match(r["m"], where)
                   and (not where_document or where_document["$contains"] in r["d"])][:limit]
            return {"ids": sel, "embeddings": [self.rows[i]["e"] for i in sel],
                    "documents": [self.rows[i]["d"] for i in sel], "metadatas": [self.rows[i]["m"] for i in sel]}

        def delete(self, where=None):
            for i in [i for i, r in self.rows.items() if self._match(r["m"], where)]:
                del self.rows[i]

        def query(self, query_embeddings, n_results, where=None):
            q = query_embeddings[0]
            scored = []
            for i, r in self.rows.items():
                if self._match(r["m"], where):
                    if len(r["e"]) != len(q):
                        raise ValueError("dimension mismatch")
                    dot = sum(a * b for a, b in zip(q, r["e"]))
                    n = math.sqrt(sum(a * a for a in q)) * math.sqrt(sum(b * b for b in r["e"])) or 1
                    scored.append((1 - dot / n, i, r))
            scored.sort(key=lambda t: t[0])
            top = scored[:n_results]
            return {"ids": [[t[1] for t in top]], "documents": [[t[2]["d"] for t in top]],
                    "metadatas": [[t[2]["m"] for t in top]], "distances": [[t[0] for t in top]]}

    class _Client:
        def __init__(self, path):
            self.cols = _STORES.setdefault(str(path), {})

        def get_or_create_collection(self, name, metadata=None):
            return self.cols.setdefault(name, _Col(name, metadata))

        def delete_collection(self, name):
            del self.cols[name]

    sys.modules["chromadb"] = types.SimpleNamespace(PersistentClient=lambda path: _Client(path))


# ---------------- fake Ollama ----------------
DIM = 768
STATE = {"installed": [config.LLM_MODEL, "nomic-embed-text:latest"], "embed_inputs": [], "chat_calls": []}


def fake_embedding(text):
    v = [0.0] * DIM
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0
    return v


def fake_chat(payload):
    system = payload["messages"][0]["content"] if payload["messages"][0]["role"] == "system" else ""
    prompt = payload["messages"][-1]["content"]
    if "meticulous financial data extraction" in system:
        wanted = prompt.split("\n")[0]
        items = []
        for cid, page, text in re.findall(r"\[(C\d+)\] \(page (\d+)\)\n(.*?)(?=\n\n\[C\d+\]|\Z)", prompt, flags=re.S):
            for metric, rx in (("Revenue", r"Revenue from operations ([\d,]+) crore"), ("Net Profit", r"Net profit ([\d,]+) crore")):
                m = re.search(rx, text)
                if m and metric in wanted:
                    items.append({"metric": metric, "period": "FY2024", "value": m.group(1),
                                  "value_num": float(m.group(1).replace(",", "")), "unit": "INR crore",
                                  "chunk": cid, "quote": m.group(0)})
        return json.dumps({"items": items})                  # JSON mode returns an object, not an array
    if "forensic financial analyst" in system:
        return "{}"
    if "break financial research questions" in system:
        return json.dumps({"sub_questions": ["What was Acme revenue from operations?"]})
    if "financial research assistant" in system:
        if STATE.get("answer_override"):
            return STATE["answer_override"](prompt)
        m = re.search(r"\[S1\] .*?\n.*?Revenue from operations ([\d,]+) crore", prompt, flags=re.S)
        return f"Step 1: Find revenue.\nAnswer: Revenue from operations was {m.group(1)} crore [S1]."
    if "senior equity research analyst" in system:
        return "Acme grew revenue (p.1)."
    if "management outlook" in system:
        return "Management expects strong demand [S1]."
    if "peer-benchmarking" in system:
        return "Acme is larger than Beta."
    return "ok"


class FakeOllama(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send(200, {"models": [{"name": n} for n in STATE["installed"]]})

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        model = payload.get("model", "")
        canon = model if ":" in model else model + ":latest"
        if canon not in STATE["installed"]:
            return self._send(404, {"error": f'model "{model}" not found, try pulling it first'})
        if self.path == "/api/embed":
            STATE["embed_inputs"].append(payload["input"])
            return self._send(200, {"embeddings": [fake_embedding(t) for t in payload["input"]]})
        if self.path == "/api/chat":
            STATE["chat_calls"].append(payload)
            return self._send(200, {"message": {"role": "assistant", "content": fake_chat(payload)}})
        self._send(404, {"error": "unknown path"})


class OllamaTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.old = {k: getattr(config, k) for k in ("OLLAMA_HOST", "DB_PATH", "CHROMA_DIR", "SEED_DIR", "UPLOAD_DIR", "REPORT_DIR")}
        config.OLLAMA_HOST = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        for k, v in cls.old.items():
            setattr(config, k, v)

    def setUp(self):
        llm.generate_json = _REAL["generate_json"]
        document_agent.retrieve_many = _REAL["retrieve_many"]
        STATE["installed"][:] = [config.LLM_MODEL, "nomic-embed-text:latest"]
        STATE["embed_inputs"].clear()
        STATE["chat_calls"].clear()
        STATE.pop("answer_override", None)
        root = Path(tempfile.mkdtemp())
        config.DB_PATH = root / "app.db"
        config.CHROMA_DIR, config.SEED_DIR = root / "chroma", root / "seed"
        config.UPLOAD_DIR, config.REPORT_DIR = root / "uploads", root / "reports"
        for d in (config.CHROMA_DIR, config.SEED_DIR, config.UPLOAD_DIR, config.REPORT_DIR):
            d.mkdir()
        document_agent._chroma_collection = None
        document_agent._query_embedding_cache.clear()
        document_agent._dims_checked.clear()
        db.init_db()

    def write_doc(self, name, revenue, profit, folder=None):
        p = (folder or config.UPLOAD_DIR) / name
        p.write_text(f"Annual report of {name[:-4]}. Revenue from operations {revenue} crore for FY2024.\n"
                     f"Net profit {profit} crore for the year. Management expects strong demand and growth "
                     f"strategy next year; outlook is positive.\n")
        return p


class TestLLMClient(OllamaTestCase):
    def test_health_ok(self):
        self.assertTrue(llm.health()["ok"])

    def test_health_missing_model_lists_pull_command(self):
        STATE["installed"][:] = [config.LLM_MODEL]
        h = llm.health()
        self.assertFalse(h["ok"])
        self.assertEqual(h["missing"], ["nomic-embed-text"])
        self.assertIn("ollama pull nomic-embed-text", h["message"])

    def test_health_server_down(self):
        old = config.OLLAMA_HOST
        config.OLLAMA_HOST = "http://127.0.0.1:9"
        try:
            h = llm.health()
        finally:
            config.OLLAMA_HOST = old
        self.assertFalse(h["server"])
        self.assertIn("ollama serve", h["message"])

    def test_generate_sends_system_options_and_json_format(self):
        out = llm.generate("hi", "be brief", json_mode=True)
        self.assertEqual(out, "ok")
        p = STATE["chat_calls"][-1]
        self.assertEqual(p["model"], config.LLM_MODEL)
        self.assertEqual([m["role"] for m in p["messages"]], ["system", "user"])
        self.assertEqual(p["format"], "json")
        self.assertFalse(p["stream"])
        self.assertEqual(p["options"]["num_ctx"], config.LLM_NUM_CTX)
        self.assertEqual(p["options"]["temperature"], 0.0)

    def test_missing_chat_model_gives_pull_hint(self):
        STATE["installed"][:] = ["nomic-embed-text:latest"]
        with self.assertRaisesRegex(RuntimeError, "ollama pull " + config.LLM_MODEL):
            llm.generate("hi")

    def test_json_object_wrapper_is_unwrapped_to_list(self):
        self.assertEqual(llm._as_list({"items": [1, 2]}), [1, 2])
        self.assertEqual(llm._as_list({"metric": "Revenue"}), [{"metric": "Revenue"}])
        self.assertEqual(llm._as_list({}), [])
        self.assertEqual(llm._as_list([3]), [3])

    def test_embed_returns_768_dim_and_matches_count(self):
        vecs = llm.embed(["a", "b", "c"])
        self.assertEqual((len(vecs), {len(v) for v in vecs}), (3, {768}))


class TestEmbeddingsAndIndex(OllamaTestCase):
    def test_collection_name_is_model_specific_and_valid(self):
        self.assertEqual(document_agent.collection_name("nomic-embed-text"), "filings__nomic-embed-text")
        self.assertEqual(document_agent.collection_name("my:model/x"), "filings__my_model_x")
        self.assertNotEqual(document_agent.collection_name(), config.LEGACY_COLLECTION)

    def test_nomic_prefixes_and_batching(self):
        old = config.EMBED_BATCH
        config.EMBED_BATCH = 2
        try:
            document_agent.embed_texts(["a", "b", "c"])
            document_agent.embed_texts(["q"], task_type="RETRIEVAL_QUERY")
        finally:
            config.EMBED_BATCH = old
        self.assertEqual(STATE["embed_inputs"], [["search_document: a", "search_document: b"],
                                                 ["search_document: c"], ["search_query: q"]])

    def test_ingest_then_retrieve(self):
        doc = document_agent.ingest(self.write_doc("Acme.txt", "1,000", "200"))
        hits = document_agent.retrieve("revenue from operations", [doc["id"]])
        self.assertTrue(hits)
        self.assertIn("1,000", hits[0]["text"])
        self.assertEqual(hits[0]["page"], 1)
        # duplicate upload is not re-embedded
        before = len(STATE["embed_inputs"])
        document_agent.ingest(config.UPLOAD_DIR / "Acme.txt")
        self.assertEqual(len(STATE["embed_inputs"]), before)

    def test_dimension_mismatch_is_reported_clearly(self):
        document_agent._collection().add(ids=["x-0"], embeddings=[[0.1, 0.2, 0.3]], documents=["old"],
                                         metadatas=[{"doc_id": "x", "company": "X", "filename": "x.txt", "page": 1}])
        with self.assertRaisesRegex(RuntimeError, "dimension mismatch.*reindex"):
            document_agent.ingest(self.write_doc("Acme.txt", "1,000", "200"))

    def test_legacy_gemini_vectors_are_never_used_and_docs_are_reindexed(self):
        # Simulate the pre-migration state: a doc in SQLite whose vectors sit in the legacy 3072-d collection.
        path = self.write_doc("Acme.txt", "1,000", "200")
        doc = {"id": "legacy0001", "filename": "Acme.txt", "company": "Acme", "file_hash": document_agent.file_hash(path),
               "n_pages": 1, "n_chunks": 1, "is_seed": 0, "status": "analyzed"}
        db.add_document(doc)
        legacy = document_agent._chroma_client().get_or_create_collection(config.LEGACY_COLLECTION)
        legacy.add(ids=["legacy0001-0"], embeddings=[[0.5] * 3072], documents=["OLD GEMINI CHUNK"],
                   metadatas=[{"doc_id": "legacy0001", "company": "Acme", "filename": "Acme.txt", "page": 1}])
        self.assertEqual([d["id"] for d in document_agent.docs_missing_vectors()], ["legacy0001"])
        self.assertEqual(document_agent.retrieve("revenue", ["legacy0001"]), [])     # nothing leaks from legacy

        done, lost = document_agent.reindex_missing()
        self.assertEqual(([d["id"] for d in done], lost), (["legacy0001"], []))
        hits = document_agent.retrieve("revenue", ["legacy0001"])
        self.assertTrue(hits)
        self.assertNotIn("OLD GEMINI", hits[0]["text"])
        self.assertEqual(legacy.count(), 1)                                            # legacy data untouched
        self.assertEqual(db.get_document("legacy0001")["status"], "analyzed")          # SQLite state preserved
        self.assertEqual(document_agent.docs_missing_vectors(), [])
        n = len(STATE["embed_inputs"])
        document_agent.reindex_missing()                                              # idempotent
        self.assertEqual(len(STATE["embed_inputs"]), n)

    def test_force_reindex_does_not_duplicate(self):
        doc = document_agent.ingest(self.write_doc("Acme.txt", "1,000", "200"))
        count = document_agent._collection().count()
        document_agent.reindex_missing(force=True)
        self.assertEqual(document_agent._collection().count(), count)
        self.assertTrue(document_agent.retrieve("revenue", [doc["id"]]))

    def test_reindex_reports_missing_source_file(self):
        db.add_document({"id": "gone000001", "filename": "Gone.pdf", "company": "Gone", "file_hash": "deadbeef",
                         "n_pages": 1, "n_chunks": 1, "is_seed": 0, "status": "indexed"})
        done, lost = document_agent.reindex_missing()
        self.assertEqual((done, [d["id"] for d in lost]), ([], ["gone000001"]))

    def test_source_found_by_hash_even_if_renamed(self):
        path = self.write_doc("Acme.txt", "1,000", "200")
        h = document_agent.file_hash(path)
        path.rename(config.UPLOAD_DIR / "renamed.txt")
        found = document_agent._find_source({"filename": "Acme.txt", "file_hash": h}, {})
        self.assertEqual(found.name, "renamed.txt")


class TestFullPipeline(OllamaTestCase):
    def test_upload_analyse_chat_compare_report(self):
        sid = db.create_session("Test")
        a = orchestrator.process_upload(self.write_doc("Acme.txt", "1,000", "200"), sid)
        b = orchestrator.process_upload(self.write_doc("Beta.txt", "500", "50"), sid)
        self.assertEqual((a["status"], b["status"]), ("analyzed", "analyzed"))

        m = {(r["name"], r["period"]): r for r in db.get_metrics(a["id"])}
        self.assertEqual(m[("Revenue", "FY2024")]["value_num"], 1000.0)
        self.assertEqual(m[("Revenue", "FY2024")]["verified"], 1)
        self.assertEqual(m[("Net Margin %", "FY2024")]["value_num"], 20.0)         # computed in Python
        self.assertEqual(db.get_flags(a["id"]), [])                                   # '{}' from the model -> no flags

        r = research_agent.answer("What was Acme's revenue?", [a["id"], b["id"]])
        self.assertTrue(r["grounded"])
        self.assertEqual(r["plan"], ["What was Acme revenue from operations?"])     # plan unwrapped from JSON object
        self.assertIn("[Acme, p.1]", r["answer"])
        self.assertEqual(r["invalid_citations"], [])

        df, units, winners = comparison_agent.build_table([a["id"], b["id"]])
        self.assertEqual(df.shape[1], 2)
        self.assertEqual(winners["Net Margin %"], "Acme")
        self.assertIn("larger", comparison_agent.commentary([a["id"], b["id"]]))

        out = config.REPORT_DIR / "r.pdf"
        report_agent.generate_report("Test", [a["id"], b["id"]], out)
        self.assertGreater(out.stat().st_size, 3000)
        self.assertTrue(out.read_bytes().startswith(b"%PDF"))

    def test_bootstrap_indexes_seed_and_reindexes_existing(self):
        self.write_doc("Seed.txt", "700", "70", folder=config.SEED_DIR)
        orchestrator.bootstrap()
        docs = db.all_documents()
        self.assertEqual([d["status"] for d in docs], ["analyzed"])
        self.assertEqual(document_agent.docs_missing_vectors(), [])


class TestResearchScopeAndGrounding(OllamaTestCase):
    """Two companies that both report FY2025 in one workspace (like AMD + NVIDIA) must never be mixed."""

    def setUp(self):
        super().setUp()
        self.sid = db.create_session("AMD , NVIDIA")
        self.nv = orchestrator.process_upload(self.write_doc("NVIDIA-2025-Annual-Report.txt", "130,497", "72,880"), self.sid)
        self.amd = orchestrator.process_upload(self.write_doc("AMD.txt", "34,639", "4,336"), self.sid)
        self.ids = [self.nv["id"], self.amd["id"]]
        STATE["chat_calls"].clear()

    def prompt_of_last_answer(self):
        return [c for c in STATE["chat_calls"] if "financial research assistant" in c["messages"][0]["content"]][-1]["messages"][-1]["content"]

    def test_company_names_derive_from_company_and_filename(self):
        self.assertIn("nvidia", research_agent.aliases(self.nv))
        self.assertIn("nvda", research_agent.aliases(self.nv))
        self.assertNotIn("annual", research_agent.aliases(self.nv))
        self.assertNotIn("2025", research_agent.aliases(self.nv))

    def test_resolve_scope(self):
        rs = research_agent.resolve_scope
        self.assertEqual(rs("What was NVIDIA's FY2025 revenue?", self.ids)[0], [self.nv["id"]])
        self.assertEqual(rs("nvda net income?", self.ids)[0], [self.nv["id"]])
        self.assertEqual(rs("AMD revenue", self.ids)[0], [self.amd["id"]])
        self.assertEqual(rs("Compare AMD and NVIDIA", self.ids)[0], self.ids)
        self.assertEqual(rs("Which company is healthier?", self.ids)[0], self.ids)
        hist = [{"role": "user", "content": "Tell me about NVIDIA revenue"}, {"role": "assistant", "content": "..."}]
        self.assertEqual(rs("How did it change from last year?", self.ids, hist)[0], [self.nv["id"]])
        self.assertEqual(rs("Compare them", self.ids, hist)[0], self.ids)       # explicit comparison ignores history

    def test_nvidia_only_question_never_retrieves_amd(self):
        res = research_agent.answer("What was NVIDIA's FY2025 revenue?", self.ids)
        prompt = self.prompt_of_last_answer()
        self.assertIn("130,497", prompt)
        self.assertNotIn("34,639", prompt)                                   # AMD's figure never reaches the model
        self.assertEqual(res["scope"], ["Nvidia"])
        self.assertTrue({s["filename"] for s in res["sources"]} <= {"NVIDIA-2025-Annual-Report.txt"})
        self.assertTrue(res["grounded"], res)
        self.assertIn("130,497", res["answer"])

    def test_comparison_uses_both_companies(self):
        research_agent.answer("Compare NVIDIA and AMD revenue", self.ids)
        prompt = self.prompt_of_last_answer()
        self.assertTrue("130,497" in prompt and "34,639" in prompt)

    def test_fabricated_figure_is_not_grounded(self):
        STATE["answer_override"] = lambda p: "Answer: NVIDIA revenue was 999,999 crore [S1]."
        res = research_agent.answer("What was NVIDIA's FY2025 revenue?", self.ids)
        self.assertFalse(res["grounded"])
        self.assertEqual([u["figure"] for u in res["unsupported"]], ["999,999"])

    def test_leaked_amd_figure_in_nvidia_answer_is_flagged(self):
        STATE["answer_override"] = lambda p: "Answer: NVIDIA revenue was 130,497 crore [S1]. AMD was 34,639."
        res = research_agent.answer("What was NVIDIA's FY2025 revenue?", self.ids)
        self.assertFalse(res["grounded"])
        self.assertEqual(res["off_scope"], ["Amd"])
        self.assertTrue(any(u["figure"] == "34,639" for u in res["unsupported"]))

    def test_company_not_in_workspace_is_refused_without_calling_the_model(self):
        db.add_document({"id": "intel00001", "filename": "intel.pdf", "company": "Intel", "file_hash": "h-intel",
                         "n_pages": 1, "n_chunks": 1, "is_seed": 0, "status": "indexed"})
        res = research_agent.answer("What was Intel's revenue?", self.ids)
        self.assertFalse(res["grounded"])
        self.assertIn("Intel", res["answer"])
        self.assertEqual(STATE["chat_calls"], [])
        self.assertEqual(res["sources"], [])


if __name__ == "__main__":
    unittest.main()
