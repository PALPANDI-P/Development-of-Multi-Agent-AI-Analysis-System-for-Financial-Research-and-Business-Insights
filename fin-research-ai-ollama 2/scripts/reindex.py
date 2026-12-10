"""Rebuild the vector index with the current local embedding model (nomic-embed-text).

    python scripts/reindex.py                 # embed only documents that have no vectors yet
    python scripts/reindex.py --reset         # drop this model's collection and rebuild every document
    python scripts/reindex.py --reanalyze     # also re-run Extraction + Red Flag agents with the local LLM
    python scripts/reindex.py --purge-legacy  # delete the old Gemini 'filings' collection (frees disk)

Old Gemini vectors live in the legacy collection 'filings' and are never queried. Document ids,
metrics, red flags, workspaces and chat history in SQLite are preserved. The original PDFs must still
be in data/uploads or data/seed.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config, db, llm, orchestrator
from agents import document_agent

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--reset", action="store_true", help="delete and rebuild the current collection")
ap.add_argument("--reanalyze", action="store_true", help="re-run extraction and red-flag agents")
ap.add_argument("--purge-legacy", action="store_true", help="delete the old Gemini collection 'filings'")
args = ap.parse_args()

h = llm.health()
if not h["ok"]:
    sys.exit(h["message"])
db.init_db()
client = document_agent._chroma_client()
if args.reset:
    try:
        client.delete_collection(document_agent.collection_name())
        print(f"Deleted collection {document_agent.collection_name()}")
    except Exception:
        pass
done, lost = document_agent.reindex_missing(progress=print, force=args.reset)
print(f"Re-indexed {len(done)} document(s); {len(lost)} source file(s) missing.")
if args.reanalyze:
    for d in done or db.all_documents():
        print(f'Re-analysing {d["company"]}...')
        orchestrator.analyze(d["id"], print)
if args.purge_legacy:
    try:
        client.delete_collection(config.LEGACY_COLLECTION)
        print(f"Deleted legacy collection '{config.LEGACY_COLLECTION}'")
    except Exception:
        print("No legacy collection found.")
sys.exit(1 if lost else 0)
