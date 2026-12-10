# ResearchIQ

ResearchIQ is a research assistant for asking questions about academic papers, comparing findings across papers, and inspecting the figures behind cited answers.

## Team setup

Install Git and Python 3.11 before starting. The pinned ChromaDB dependency has a prebuilt `chroma-hnswlib` wheel for 64-bit CPython 3.11 on Windows.

### 1. Clone the repository

```sh
git clone https://github.com/MihirPatel20/ResearchIQ.git
cd ResearchIQ
```

### 2. Create a virtual environment and install dependencies

Run the commands for your operating system from the repository root. Each command uses the Python interpreter inside `.venv`, so activation is optional.

**Windows (PowerShell)**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=chroma-hnswlib -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

**macOS or Linux**

```sh
python3.11 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m pip check
```

### 3. Configure Gemini

Copy `.env.example` to `.env` and set `GEMINI_API_KEY` in the local copy. In PowerShell, use `Copy-Item .env.example .env`. On macOS or Linux, use `cp .env.example .env`. Keep an existing `.env` if you already configured it.

### 4. Index papers and start ResearchIQ

Use live mode for persistent ChromaDB indexing and Gemini answers. On PowerShell, run these commands from the repository root:

```powershell
$env:RESEARCHIQ_MOCK = "0"
# Run once to register and index any PDFs already in raw_pdfs.
./.venv/Scripts/python.exe -m src.ingest (Get-ChildItem ./data/raw_pdfs -Filter *.pdf -File).FullName
./.venv/Scripts/python.exe -m streamlit run app.py
```

Open **Add a paper** in the **Paper Library** for new uploads. Re-index one catalogue entry with `python -m src.ingest --paper paper1`, or rebuild all catalogue entries with `python -m src.ingest`. Restart Streamlit after indexing in a separate process so the app loads the updated index.

## Repository structure

```text
researchiq/
├── .env.example                 # Template for GEMINI_API_KEY (never commit real .env)
├── .gitignore                   # Ignore .env, __pycache__, chroma_db/, data/images/
├── requirements.txt             # All pip dependencies pinned for quick team setup
├── README.md                    # Subham: Setup guide, architecture image & eval metrics
│
├── data/                        # Managed by Subham & Mihir
│   ├── raw_pdfs/                # Subham: 8–10 downloaded topic PDFs
│   ├── images/                  # Mihir: Auto-generated 150 DPI figure PNGs
│   └── catalogue.json           # Subham: Paper titles, authors, years, URLs, licenses
│
├── chroma_db/                   # Mihir: Local persistent ChromaDB vector store
│
├── src/                         # Core application modules
│   ├── __init__.py
│   ├── schema.py                # Shared Pydantic/Dict models (Chunk, AgentState, Response)
│   ├── ingest.py                # Mihir: PDF/DOCX extraction, 150 DPI PNGs & VLM captions
│   ├── retriever.py             # Mihir: ChromaDB + BM25 hybrid search & paper filtering
│   ├── agents.py                # Ganesh & Joel: Router, parallel workers, Vision LLM & guardrails
│   └── prompts.py               # Ganesh & Joel: System prompts & <untrusted_paper_content> tags
│
├── app.py                       # Likhit: 3-tab Streamlit UI & side-by-side figure viewer
│
├── assets/                      # Architecture diagrams & screenshots for README/demo
│   └── architecture.png
│
└── eval/                        # Managed by Subham
    ├── eval_set.json            # 16 gold test cases (facts, compare, visual, abstention, injection)
    ├── run_eval.py              # Automated Recall@5, MRR, Citation & Groundedness scorer
    └── results.json             # Generated benchmark logs & failure analysis
```
