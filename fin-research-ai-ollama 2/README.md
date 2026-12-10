# Multi-Agent Financial Research System — local edition (Ollama)

Six cooperating AI agents read real company filings and produce grounded, cited analysis
and an analyst-style PDF report. Built for the Infosys Springboard internship.
Stack: Python, Streamlit, ChromaDB, SQLite, PyMuPDF, ReportLab, **Ollama (Qwen2.5 + nomic-embed-text)**.

This edition runs **100% locally** on a Mac (Apple Silicon): no API key, no quota, no cloud calls.

| Role | Model | Notes |
|---|---|---|
| Chat / agents | `qwen2.5:3b-instruct` (~1.9 GB) | default, sized for an 8 GB MacBook M2. With 16 GB+ you may set `LLM_MODEL=qwen2.5:7b-instruct` (~4.7 GB) for better answers |
| Embeddings | `nomic-embed-text` (768-d, ~274 MB) | |

## Setup (Windows)
```powershell
# 1. Install Ollama from https://ollama.com/download (or `winget install Ollama.Ollama`)
#    Start Ollama (`ollama serve` or launch the Ollama app), then pull models:
ollama pull qwen2.5:3b-instruct
ollama pull nomic-embed-text

# 2. Python environment (Python 3.12+)
cd "fin-research-ai-ollama 2"
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. Run
.\run.bat
# or: .\venv\Scripts\python.exe -m streamlit run app.py
```

## Setup (macOS, Apple Silicon) — exact commands
```bash
# 1. Install and start Ollama (needs Homebrew: https://brew.sh)
brew install ollama
brew services start ollama            # runs the server in the background (or run `ollama serve` in a spare terminal)

# 2. Download the models (one-time, ~5 GB)
ollama pull qwen2.5:3b-instruct     # ~1.9 GB (8 GB Mac)
ollama pull nomic-embed-text
ollama list                           # both should be listed

# 3. Python environment (Python 3.10+; `brew install python@3.12` if needed)
cd fin-research-ai-ollama
python3 -m venv venv && source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# 4. Run
streamlit run app.py
```
Open http://localhost:8501. `.env` is optional (defaults already fit an 8 GB Mac: 3B model, 8192-token context). On a 16 GB+ Mac you can use the
bigger model: `ollama pull qwen2.5:7b-instruct`, then `cp .env.example .env` and set `LLM_MODEL=qwen2.5:7b-instruct`.
If Ollama is not running or a model is missing, the app stops at start-up and shows the exact command to run.

Optional: put 3-4 text-based annual-report PDFs in `data/seed/` (indexed and analysed on first launch).

## Migrating existing data from the Gemini version (re-indexing)
Gemini vectors (3072-d) and nomic vectors (768-d) are incompatible, so the app stores nomic vectors in a
**new collection** (`filings__nomic-embed-text`). Old vectors stay in the legacy `filings` collection and are never queried.
Your documents, metrics, flags, workspaces and chat history in SQLite are kept.

* **Automatic:** on first launch the app finds documents that have no vectors yet and re-embeds them from
  `data/uploads` / `data/seed` (a few minutes). Nothing else to do.
* **Manual:**
```bash
python scripts/reindex.py                 # embed only documents that have no vectors yet
python scripts/reindex.py --reset         # drop the nomic collection and rebuild everything
python scripts/reindex.py --reanalyze     # also re-run Extraction + Red Flag with Qwen (replaces the Gemini-made metrics)
python scripts/reindex.py --purge-legacy  # delete the old Gemini vectors to free disk space
```
If a PDF is no longer in `data/uploads` / `data/seed`, it is reported and must be re-uploaded. Caution: `--reset` deletes the nomic vectors of every document, so first make sure all PDFs are still in those folders (the script lists any that are missing).
Changing `EMBED_MODEL` later creates yet another collection; run `python scripts/reindex.py` afterwards.

## Applying this update to a project you already use (keeps ALL your data)
This ZIP contains code plus a copy of `data/` as it was when it was sent to me. **Do not overwrite your live `data/`
folder with it.** Either of these keeps your database, PDFs, workspaces and vector index intact:
```bash
# Option A (recommended): new folder, then bring your live data across
unzip fin-research-ai-ollama.zip -d ~/fin-research-ai-ollama-new
rm -rf ~/fin-research-ai-ollama-new/fin-research-ai-ollama/data
cp -R /PATH/TO/YOUR/CURRENT/PROJECT/data ~/fin-research-ai-ollama-new/fin-research-ai-ollama/data

# Option B: copy only the code over your current project (never touches data/ or .env)
unzip fin-research-ai-ollama.zip -d /tmp/frai
rsync -av --exclude 'data/' --exclude '.env' --exclude 'venv/' /tmp/frai/fin-research-ai-ollama/ /PATH/TO/YOUR/CURRENT/PROJECT/
```
Then fix the metrics you already have **without any AI model and without deleting anything** (backs up `data/app.db` first):
```bash
source venv/bin/activate
python scripts/reverify.py --dry-run     # preview what would change
python scripts/reverify.py               # apply: re-verify stored metrics, add scanner-proven rows, rebuild ratios + rule flags
```
The same action is available in the app: *Agent workflow -> Re-verify stored metrics...* (it also backs up the database).
Backups are written to `data/backups/`. Nothing is deleted: a metric that fails the stricter checks stays in the table as
"unverified" with the reason in the `note` column. Text-scan (AI) red flags are kept as they are.

## What the Extraction / Red Flag / Comparison fixes do
* **Extraction:** a metric is verified by the *document*, not by how well the model copied its quote. The printed number must be a
  whole number in an excerpt, next to the right row label (not "Cost of revenue"), in the right year column (header detected, even
  on the previous passage / with note-reference columns), with the unit/scale taken from the table heading. The stored quote and page
  come from the document. A deterministic table scanner supplements the model. Conflicting values are never guessed.
* **Red flags:** rules run only on verified metrics, in compatible units, between consecutive fiscal years, and show their evidence
  (metrics, values, pages). Added: operating loss/decline, interest coverage, negative equity, liabilities > assets, negative free cash
  flow, cash decline. Text-scan flags must quote the filing, be on-topic, and not be negated ("no material weakness") or hypothetical.
* **Comparison:** one shared reporting period per metric, scale conversion (million/billion/crore), no mixing of currencies, charts
  built from the same table (and a per-period trend chart, oldest to newest).
* **Research chat:** company-scoped retrieval; figures in an answer must appear in the sources it cites, otherwise it is flagged unverified.

## Using it
1. Create a **session** in the sidebar (seed documents attach automatically). Delete old sessions from **All workspaces**; their chat history is removed, while indexed PDFs remain available for comparison.
2. **Documents**: upload more PDFs; the Document -> Extraction -> Red Flag pipeline runs automatically.
3. **Analysis**: red flags and extracted metrics, each with page + verbatim quote and a verified badge.
4. **Comparison**: select any analyzed PDFs across workspaces for side-by-side benchmarking.
5. **Research Chat**: ask multi-part questions; see the reasoning plan and exact sources.
6. **Report**: generate and download the PDF.

Speed: a 100+ page filing takes a few minutes to analyse on an M2 (4 focused Qwen calls per document); chat
answers take roughly 10-40 s. The first request after launch is slower while the model loads.

## Agents
| Agent | File |
|---|---|
| Document | `agents/document_agent.py` |
| Extraction | `agents/extraction_agent.py` |
| Red Flag | `agents/red_flag_agent.py` |
| Comparison | `agents/comparison_agent.py` |
| Research | `agents/research_agent.py` |
| Report | `agents/report_agent.py` |
Orchestration: `orchestrator.py` · Ollama wrapper: `llm.py` · data layer: `db.py` · UI: `app.py`

## Testing
```bash
python -m unittest tests.test_offline tests.test_ollama_local tests.test_agent_fixes tests.test_real_documents -v   # 100 tests, no Ollama needed
python scripts/e2e_check.py                                        # real end-to-end run: needs Ollama + models + PDFs
```
`tests/test_real_documents.py` runs against passages of the real NVIDIA and AMD reports (`tests/fixtures/real_docs.json`) and the
metrics that were stored before these fixes. The other suites use a fake local Ollama server.
For an extraction-accuracy score, copy `tests/golden_template.json` to `tests/golden.json`, fill in
5-8 numbers per company read from the PDFs, and re-run `e2e_check.py`.

Limitations: scanned (image-only) PDFs are not supported (no OCR); a 7B local model is less accurate than a large
hosted model (code-side quote/number verification drops anything it cannot prove, so expect fewer verified
metrics rather than wrong ones); absolute figures across companies may use different units/currencies.
