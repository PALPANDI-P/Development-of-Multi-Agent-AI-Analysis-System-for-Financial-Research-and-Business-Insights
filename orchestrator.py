"""Multi-agent orchestration layer.

On upload (sequential):  Document Agent -> Extraction Agent -> Red Flag Agent
On demand:               Research Agent, Comparison Agent, Report Agent
Each stage reports progress to the UI; a failure in one stage never loses earlier results.
"""
import db
from agents import document_agent, extraction_agent, red_flag_agent


def analyze(doc_id: str, progress=None):
    say = progress or (lambda m: None)
    try:
        extraction_agent.run(doc_id, say)
        red_flag_agent.run(doc_id, say)
        db.set_doc_status(doc_id, "analyzed")
        return True
    except Exception as e:
        say(f"Analysis failed: {e}")
        db.set_doc_status(doc_id, "indexed")
        return False


def reverify(doc_id: str, supplement: bool = True, progress=None):
    """Re-verify stored metrics against the indexed text (no LLM, nothing deleted) and refresh rule flags."""
    say = progress or (lambda m: None)
    res = extraction_agent.reverify(doc_id, supplement=supplement, progress=say)
    flags = red_flag_agent.refresh_rule_flags(doc_id)
    say(f"Re-verified: {sum(r['verified'] for r in res['rows'])}/{len(res['rows'])} metrics verified, {len(flags)} flags")
    return res


def process_upload(path, session_id, progress=None):
    say = progress or (lambda m: None)
    doc = document_agent.ingest(path, progress=say)
    db.attach_document(session_id, doc["id"])
    if doc["status"] != "analyzed":
        analyze(doc["id"], say)
    return db.get_document(doc["id"])


def bootstrap(progress=None):
    """App start-up: init DB, index seed docs, re-embed documents that have no vectors for the
    current embedding model (e.g. after the Gemini -> Ollama switch), analyse anything not analysed yet."""
    say = progress or (lambda m: None)
    db.init_db()
    document_agent.load_seed_documents(progress=say)
    document_agent.reindex_missing(progress=say)
    for d in db.unanalyzed_documents():
        say(f'Analysing {d["company"]}...')
        analyze(d["id"], say)
