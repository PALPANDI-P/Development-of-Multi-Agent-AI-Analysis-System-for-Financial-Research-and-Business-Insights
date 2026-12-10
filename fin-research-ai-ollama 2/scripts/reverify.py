"""Re-verify already-extracted metrics against the indexed documents (no LLM, no Ollama needed for this step
except that the passages must already be embedded in ChromaDB), rebuild computed ratios and rule-based red flags.

    python scripts/reverify.py                # all analysed documents; backs up data/app.db first
    python scripts/reverify.py --no-scan      # only re-check stored rows, do not add scanner-proven rows
    python scripts/reverify.py --dry-run      # show what would change, write nothing

Nothing is deleted: a stored metric that fails the stricter checks stays in the table as "unverified" with the
reason in its note. Text-scan red flags from the LLM are kept as they are.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import db, orchestrator
from agents import extraction_agent

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--no-scan", action="store_true", help="do not add rows found by the statement scanner")
ap.add_argument("--dry-run", action="store_true", help="report only, change nothing")
args = ap.parse_args()

db.init_db()
docs = [d for d in db.all_documents() if d["status"] == "analyzed" or db.get_metrics(d["id"])]
if not docs:
    sys.exit("No analysed documents found.")
if not args.dry_run:
    print("Backup written to", db.backup("before-reverify"))
for d in docs:
    print(f'\n== {d["company"]} ({d["filename"]})')
    if args.dry_run:
        res = extraction_agent.reverify(d["id"], supplement=not args.no_scan, apply=False, progress=print)
    else:
        res = orchestrator.reverify(d["id"], supplement=not args.no_scan, progress=print)
    for line in res["changes"]:
        print("  -", line)
    rows = res["rows"]
    print(f'  {sum(r["verified"] for r in rows if r["source"] == "extracted")} verified / '
          f'{sum(1 for r in rows if r["source"] == "extracted")} extracted, '
          f'{sum(1 for r in rows if r["source"] == "computed")} computed')
