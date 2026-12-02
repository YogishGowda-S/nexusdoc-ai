# NexusDoc AI – Intelligent Document Intelligence Platform

**NexusDoc AI** is an AI-powered multi-document intelligence web application built with **Python**, **Streamlit**, **TF-IDF retrieval (scikit-learn)**, and the **Groq API**. Designed for students, researchers, and professionals, it transforms collections of PDFs, Word documents, and text files into an interactive, citation-grounded knowledge workspace.

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Proposed Solution](#proposed-solution)
- [Main Features](#main-features)
- [Technology Stack](#technology-stack)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Installation Instructions](#installation-instructions)
- [How to Obtain a Groq API Key](#how-to-obtain-a-groq-api-key)
- [How to Configure the `.env` File](#how-to-configure-the-env-file)
- [How to Run the Application](#how-to-run-the-application)
- [Screenshots](#screenshots)
- [Testing Instructions](#testing-instructions)
- [Limitations](#limitations)
- [Future Enhancements](#future-enhancements)

---

## Problem Statement

Students, researchers, and working professionals frequently need to analyze dozens of PDFs, policy documents, and research briefs under tight deadlines. Traditional keyword search misses context, while generic chatbots often hallucinate answers without pointing back to where information actually came from—or fail silently when an answer is not present in the source files.

## Proposed Solution

**NexusDoc AI** combines fast local document parsing and TF-IDF chunk retrieval with high-speed LLM inference on Groq:

1. **Extracts & Preserves Metadata:** Parses PDF, DOCX, and TXT files while retaining document filenames and page numbers wherever available.
2. **Retrieves Relevant Evidence First:** Splits documents into overlapping chunks and uses scikit-learn TF-IDF cosine similarity to retrieve only the most relevant passages—never dumping entire large documents blindly into the prompt.
3. **Generates Grounded Answers with Citations:** Prompts the Groq LLM strictly with numbered source passages and validates every returned citation against the retrieved chunks, refusing to invent answers when evidence is missing.

---

## Main Features

- **Multi-Document Upload & Management:** Upload multiple `.pdf`, `.docx`, and `.txt` files simultaneously, view extraction statistics (pages, words, characters, chunks), inspect warnings for empty or scanned PDFs, load bundled sample documents, or remove files individually.
- **Grounded Document Q&A & Evidence Panel:** Session-aware chat interface that provides verified citations (source filename, page number, similarity score, extracted passage, and answer-to-evidence relationship) and explicitly states when information is not found.
- **Multi-Level Document Summarization:** Generates a short summary, detailed summary, key points, important findings, and action items for one or multiple documents, with one-click Markdown export.
- **Multi-Document Comparison:** Compares two or more uploaded documents to surface common information, major differences, contradictions, unique findings per file, and coverage gaps.
- **AI Quiz Generator:** Builds customizable multiple-choice quizzes (4 options per question) from uploaded documents with automatic scoring, performance bands, explanations, and source citations.
- **Live Evaluation Dashboard:** Runs real test cases (supported and unsupported questions) through the retrieval and Q&A pipeline and computes retrieval hit rate, citation availability, answer generation success, grounding alignment, and response time strictly from actual runs.
- **Settings & Model Discovery:** Safely checks `.env` configuration status without exposing secrets, queries `client.models.list()` to inspect models available on your Groq account, lets you switch `GROQ_MODEL`, and tunes chunking/top-k retrieval parameters.

---

## Technology Stack

- **Web Interface:** Streamlit
- **LLM Inference:** Official Groq Python SDK (`groq`)
- **PDF Extraction:** PyMuPDF (`pymupdf`)
- **DOCX Extraction:** `python-docx`
- **Retrieval Engine:** `scikit-learn` (`TfidfVectorizer` + cosine similarity)
- **Configuration:** `python-dotenv`
- **Automated Testing:** `pytest`

---

## Architecture

```mermaid
flowchart LR
    U["Uploaded Files (PDF / DOCX / TXT)"] --> DP["Document Processor (PyMuPDF / python-docx)"]
    DP --> TC["Overlapping Text Chunker (Preserves Name & Page)"]
    TC --> RET["TF-IDF Retriever (scikit-learn)"]
    Q["User Query"] --> RET
    RET -->|Top-K Relevant Chunks| GATE{"Sufficient Evidence?"}
    GATE -->|No| REFUSE["Explicitly Report: Not Found"]
    GATE -->|Yes| GROQ["Groq LLM API (GROQ_MODEL)"]
    GROQ --> MAP["Citation Validator & Evidence Panel"]
    DP --> MODS["Summarizer / Comparator / Quiz / Evaluator"]
    MODS --> GROQ
```

---

## Project Structure

```text
nexusdoc-ai/
├── app.py                          # Main Streamlit web application
├── requirements.txt                # Python dependencies
├── .env.example                    # Environment variable template
├── .gitignore                      # Excludes .env, .venv, caches, and user uploads
├── README.md                       # Project documentation
├── .streamlit/
│   └── config.toml                 # Dark navy SaaS theme & upload limits
├── modules/
│   ├── __init__.py
│   ├── document_processor.py       # PDF, DOCX, TXT extraction & budget sampling
│   ├── text_chunker.py             # Meaningful overlapping text chunker
│   ├── retriever.py                # TF-IDF indexing and cosine similarity search
│   ├── groq_service.py             # Secure Groq SDK wrapper & model discovery
│   ├── document_qa.py              # Grounded Q&A with verified citation mapping
│   ├── summarizer.py               # Structured single/multi-document summarization
│   ├── document_comparator.py      # Cross-document comparison engine
│   ├── quiz_generator.py           # Grounded MCQ quiz creation & scoring
│   └── evaluator.py                # Live QA grounding evaluation pipeline
├── tests/
│   ├── test_document_processor.py
│   ├── test_chunking.py
│   ├── test_retriever.py
│   └── test_qa_and_error_handling.py
└── sample_documents/
    ├── healthcare_ai_report.pdf
    ├── enterprise_ai_policy.docx
    └── clean_energy_grid_ai.txt
```

---

## Installation Instructions

### Prerequisites

- **Python 3.11+** (tested with Python 3.14)
- **pip** (included with Python)
- **Git** (optional, for cloning/version control)

### Step-by-Step Setup

1. **Clone or open the project folder:**
   ```bash
   cd nexusdoc-ai
   ```

2. **Create and activate a virtual environment:**

   On **Windows (PowerShell)**:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   On **macOS / Linux**:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## How to Obtain a Groq API Key

1. Visit the Groq Console at [https://console.groq.com/keys](https://console.groq.com/keys).
2. Sign in or create a free GroqCloud account.
3. Click **Create API Key**, give it a name (e.g., `nexusdoc-ai`), and copy the generated key immediately.
4. Keep this key private—never commit it to Git or paste it into source code.

---

## How to Configure the `.env` File

1. Copy the template file `.env.example` to `.env`:

   On **Windows (PowerShell)**:
   ```powershell
   Copy-Item .env.example .env
   ```

   On **macOS / Linux**:
   ```bash
   cp .env.example .env
   ```

2. Open `.env` in a text editor and set your key and preferred model:
   ```dotenv
   GROQ_API_KEY=gsk_your_actual_groq_api_key_here
   GROQ_MODEL=llama-3.3-70b-versatile
   ```

3. **How to change the model later:**
   - Update `GROQ_MODEL` in `.env` (for example, to `llama-3.1-8b-instant` for faster responses or `openai/gpt-oss-120b`), **or**
   - Open the **Settings** page in the NexusDoc AI sidebar and click **Fetch Available Models from My Groq Account** to inspect active models and switch models for your current session.

---

## How to Run the Application

With your virtual environment activated, launch Streamlit:

```bash
streamlit run app.py
```

If `streamlit` is not on your PATH, run it via the virtual environment's Python:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Then open the URL printed in your terminal (typically `http://localhost:8501`) in your browser.

---

## Deploying to Streamlit Community Cloud

1. Push this repository (without `.env`) to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io), click **Create app**, select your repository and branch (`main`), and set **Main file path** to `app.py`.
3. Open **Advanced settings → Secrets** and add:
   ```toml
   GROQ_API_KEY = "gsk_your_actual_groq_api_key_here"
   GROQ_MODEL = "openai/gpt-oss-20b"
   ```
4. Click **Deploy**. NexusDoc AI automatically reads `st.secrets` on Streamlit Community Cloud while keeping `.env` support for local development.

---

## Screenshots

Add screenshots of your running application in `docs/screenshots/` after launching locally:

- **Dashboard & Multi-Document Upload:** `docs/screenshots/dashboard.png` *(KPI metrics, file uploader, document list, and recent activity)*
- **Ask Documents & Evidence Panel:** `docs/screenshots/ask_documents.png` *(Chat Q&A with verified source citations and extracted passage evidence)*
- **Compare Documents & Evaluation:** `docs/screenshots/compare_and_eval.png` *(Cross-document synthesis and live evaluation metrics)*

---

## Testing Instructions

Run the automated test suite using `pytest`:

```bash
pytest -v
```

Or using the virtual environment directly on Windows:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

The test suite validates:
- PDF, DOCX (paragraphs, tables, page breaks), and TXT extraction
- Empty file and scanned (non-OCR) PDF warnings
- Oversized file and unsupported format rejection
- Overlapping text chunking and page/document metadata preservation
- TF-IDF retrieval ranking, document filtering, and evidence threshold gating
- Missing API key handling, unsupported question refusal, hallucinated citation filtering, quiz scoring, and evaluation metrics

---

## Limitations

- **No OCR for Scanned PDFs:** Image-only scanned PDFs without an embedded text layer cannot be extracted and will trigger a warning.
- **Lexical Retrieval:** TF-IDF matches keywords and n-grams accurately and offline, but may miss pure synonyms when exact terminology differs significantly from the document wording.
- **Groq Free-Tier Limits:** Large documents are sampled or retrieved in top-k chunks to stay within Groq free-tier tokens-per-minute (TPM) and context limits.
- **Session-Scoped State:** Uploaded documents and chat history reside in memory for the active browser session and are cleared when the server restarts.

---

## Future Enhancements

- Hybrid dense semantic embeddings + TF-IDF reranking (with optional local/free vector index)
- OCR fallback (e.g., Tesseract) for scanned image-only PDFs
- Persistent user workspaces and exportable PDF/JSON audit reports
- Streaming token responses in the Q&A chat interface
