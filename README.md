# Claims Denial Analyzer & Appeal Letter Drafter (POC)

An AI-assisted proof of concept for healthcare revenue cycle teams. Upload a payer **claims denial letter (PDF)**, and the app will:

1. **Validate** that the document really is a denial letter (and reject invoices, lab reports, etc.)
2. **Extract** structured claim details (claim #, patient, service date, CPT/diagnosis codes, payer, denial reason)
3. **Analyze** the denial: category, root cause, key findings, required documents, next actions, and appeal success likelihood
4. **Draft** a professional, editable appeal letter ready to download

Built with **LangChain**, **Groq** (default model `openai/gpt-oss-120b`, configurable), **Pydantic** structured outputs, and **Streamlit**, with optional **Langfuse** tracing for every LLM call.

![Claims Denial Analyzer – upload step](docs/screenshot.png)

> ⚠️ This is a proof of concept. Do not upload real patient data (PHI) unless you have the proper agreements in place with the LLM provider. Review every generated letter before sending it.

---

## Architecture

```mermaid
flowchart LR
    U([Billing / RCM user]) -->|Upload PDF or enter manually| UI

    subgraph APP["Streamlit app — claims_denial_main.py"]
        UI[Streamlit UI<br/>4-step workflow<br/>session_state]
        PP[PDFParser<br/>PyPDF2 text extraction]

        subgraph CHAINS["LangChain chains — prompt | LLM | parser"]
            V[PDFValidator<br/>→ PDFValidationResult]
            X[PDFClaimExtractor<br/>→ ClaimData]
            A[DenialAnalyzer<br/>→ DenialAnalysis]
            G[AppealLetterGenerator<br/>→ letter text]
        end
    end

    UI --> PP --> V
    V -->|is_denial_letter = true| X
    V -.->|false: show reason, stop| UI
    X -->|prefill editable form| UI
    UI -->|reviewed ClaimData| A
    A -->|analysis| UI
    UI -->|ClaimData + analysis| G
    G -->|draft letter| UI
    UI -->|Download .txt| U

    CHAINS <-->|ChatGroq API| GROQ[(Groq Cloud<br/>GROQ_MODEL · default openai/gpt-oss-120b)]
    CHAINS -.->|CallbackHandler, optional| LF[(Langfuse<br/>traces, tokens, latency)]
    ENV[/.env<br/>GROQ_API_KEY<br/>LANGFUSE_*/] -.-> APP
```

### Request flow

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit UI
    participant PDF as PDFParser
    participant VAL as PDFValidator
    participant EXT as PDFClaimExtractor
    participant ANA as DenialAnalyzer
    participant GEN as AppealLetterGenerator
    participant LLM as Groq LLM (gpt-oss-120b)

    User->>UI: Step 1 – upload denial letter PDF
    UI->>PDF: extract_text_from_pdf()
    PDF-->>UI: raw text
    UI->>VAL: validate_pdf_content(first 3,000 chars)
    VAL->>LLM: classification prompt (temp 0.1)
    LLM-->>VAL: JSON → PDFValidationResult
    alt Not a denial letter
        VAL-->>UI: detected type + reasoning
        UI-->>User: ❌ reject and stop
    else Valid denial letter
        UI->>EXT: extract_claim_info(text)
        EXT->>LLM: extraction prompt (temp 0.1)
        LLM-->>EXT: JSON → ClaimData
        EXT-->>UI: prefilled fields
    end
    User->>UI: Step 2 – review / edit claim fields
    UI->>ANA: analyze_denial(ClaimData)
    ANA->>LLM: analysis prompt (temp 0.3)
    LLM-->>ANA: JSON → DenialAnalysis
    ANA-->>UI: Step 3 – category, root cause, actions
    User->>UI: Generate appeal letter
    UI->>GEN: generate_letter(ClaimData, DenialAnalysis)
    GEN->>LLM: letter prompt (temp 0.5)
    LLM-->>GEN: letter text
    GEN-->>UI: Step 4 – editable draft
    UI-->>User: download appeal letter
```

### Components

| Component | Role | Output |
|---|---|---|
| `PDFParser` | Extracts text from the uploaded PDF with PyPDF2 | `str` |
| `PDFValidator` | LLM classifier that accepts only payer denial letters / EOBs / remittance advice | `PDFValidationResult` (`is_denial_letter`, `confidence`, `detected_document_type`, `reasoning`, `key_indicators`) |
| `PDFClaimExtractor` | Pulls structured claim fields out of the letter, with `UNKNOWN` defaults when a field is missing | `ClaimData` |
| `DenialAnalyzer` | Classifies the denial and produces an action plan | `DenialAnalysis` (`category`, `confidence`, `root_cause`, `key_findings`, `required_documents`, `suggested_actions`, `success_probability`) |
| `AppealLetterGenerator` | Writes a formal appeal letter from the claim and the analysis | Letter text |
| Langfuse `CallbackHandler` | Attached to every chain when configured; traces prompts, outputs, tokens, and latency | — |

Each LLM component is a LangChain Expression Language chain: `ChatPromptTemplate | ChatGroq | PydanticOutputParser`. That gives typed, validated JSON instead of free text.

### Supported denial categories

Prior authorization · Coding/documentation error · Service not covered · Timely filing · Medical necessity · Duplicate claim · Coordination of benefits · Eligibility & enrollment · Patient responsibility · Contractual/pricing · Missing information · Provider credentialing · Bundling/NCCI edits

---

## Repository layout

| File | Description |
|---|---|
| [`claims_denial_main.py`](claims_denial_main.py) | **Main app.** Groq-hosted LLM, PDF validation, Langfuse tracing |
| [`claims_denial_python.py`](claims_denial_python.py) | Earlier version of the same workflow on Google Gemini (`gemini-2.5-flash-lite`) |
| [`claims_denial_agent.py`](claims_denial_agent.py) | Agentic variant: a deterministic 7-step tool workflow (extract → validate CPT → validate diagnosis → payer policy → medical necessity → analyze → letter) with DuckDuckGo web lookups |
| [`samples/`](samples/) | A fictional denial letter PDF to try the app with, and the script that generates it |
| [`tests/`](tests/) | Offline unit tests (no API key or network needed) |
| [`docs/`](docs/) | README screenshot |
| [`.streamlit/secrets.toml.example`](.streamlit/secrets.toml.example) | Secrets template for Streamlit Community Cloud |
| [`.github/workflows/tests.yml`](.github/workflows/tests.yml) | GitHub Actions: runs the tests on every push and pull request |
| [`LANGFUSE_INTEGRATION.md`](LANGFUSE_INTEGRATION.md) | How Langfuse tracing is wired in and what it records |
| [`requirements.txt`](requirements.txt) | Runtime dependencies |
| [`requirements-dev.txt`](requirements-dev.txt) | Test and lint tools |
| [`pytest.ini`](pytest.ini) | Test configuration |
| [`.env.example`](.env.example) | Template for the environment variables the apps read |
| [`LICENSE`](LICENSE) | MIT license |

---

## Getting started

### Prerequisites

- Python 3.10+
- A [Groq API key](https://console.groq.com/keys)
- *(Optional)* A [Langfuse](https://langfuse.com) project, cloud or self-hosted, for tracing
- *(Optional)* A Google AI Studio key, only for the Gemini version

### Install

```bash
git clone https://github.com/shubhampawar16/claims_denial_poc.git
cd claims_denial_poc

python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

### Configure

Copy `.env.example` to `.env` and fill in your keys. `.env` is listed in `.gitignore` and must never be committed.

```bash
cp .env.example .env        # Windows: copy .env.example .env
```

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b   # optional; any chat model your Groq org can use

# Optional – Langfuse tracing
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_BASE_URL=http://localhost:3000   # or https://cloud.langfuse.com

# Optional – only for claims_denial_python.py
GOOGLE_API_KEY=your_google_api_key
```

Groq retires models from time to time. If you see a `model_not_found` error, pick a current model from the [Groq models page](https://console.groq.com/docs/models) and set `GROQ_MODEL`.

Tracing turns on only when both `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are set. Without them, the sidebar shows **Langfuse Tracking: Disabled** and the app works normally.

### Run

```bash
# Main app (Groq)
streamlit run claims_denial_main.py

# Gemini version
streamlit run claims_denial_python.py

# Agentic workflow version
streamlit run claims_denial_agent.py
```

Then open http://localhost:8501.

### Deploy to Streamlit Community Cloud

The file to deploy is **`claims_denial_main.py`**.

1. Go to [share.streamlit.io](https://share.streamlit.io) and click **Create app**, then choose to deploy from a GitHub repo.
2. Repository: `shubhampawar16/claims_denial_poc` · Branch: `main` · **Main file path: `claims_denial_main.py`**
3. Under **Advanced settings**, choose Python 3.11 and paste your keys into **Secrets**, using [`.streamlit/secrets.toml.example`](.streamlit/secrets.toml.example) as the template. At minimum you need `GROQ_API_KEY`. Streamlit exposes root-level secrets as environment variables, so the app reads them without code changes.
4. Click **Deploy**. Streamlit installs `requirements.txt` automatically.

For tracing on a cloud deploy, point `LANGFUSE_BASE_URL` at Langfuse Cloud or another public host, because `localhost` isn't reachable from Streamlit's servers. To deploy the Gemini or agentic version instead, set the main file path to `claims_denial_python.py` or `claims_denial_agent.py` and add the keys that version needs.

### Try it with the sample letter

Upload [`samples/sample_denial_letter.pdf`](samples/sample_denial_letter.pdf). It is a **fictional** prior-authorization denial for a lumbar MRI, with no real patient or payer data. The app should accept it as a denial letter, prefill the claim fields, and classify it as an authorization denial.

### Run the tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests cover PDF text extraction and the data models. They don't call any LLM, so no API key is needed.

---

## Using the app

1. **Upload a denial letter PDF**, or click **Skip & Enter Manually**. Documents that are not denial letters are rejected, and the app shows the detected document type and its reasoning.
2. **Review and edit** the extracted claim fields. The model can misread values, so check them.
3. **Analyze.** You get the denial category, a confidence score, the root cause, key findings, required documents, suggested actions, and appeal success probability.
4. **Generate the appeal letter.** Edit it in place, then download it as a `.txt` file.

Use **Start New Analysis** in the sidebar to reset the session.

---

## Tech stack

| Layer | Technology |
|---|---|
| UI | Streamlit |
| Orchestration | LangChain (LCEL chains, `PydanticOutputParser`) |
| LLM | Groq `openai/gpt-oss-120b` by default, set via `GROQ_MODEL` (Gemini `gemini-2.5-flash-lite` in the earlier version) |
| Schemas | Pydantic v2 |
| Document parsing | PyPDF2 |
| Observability | Langfuse (optional) |
| Web lookups (agentic variant) | DuckDuckGo Search |

---

## POC coverage

| POC component | Status | Where |
|---|---|---|
| Document intake (PDF upload, or manual entry) | ✅ Done | `PDFParser`, Step 1 UI |
| Guardrail: reject documents that aren't denial letters | ✅ Done | `PDFValidator` |
| Structured claim extraction | ✅ Done | `PDFClaimExtractor` → `ClaimData` |
| Human review and editing of extracted fields | ✅ Done | Step 2 form |
| Denial categorization, root cause and action plan | ✅ Done | `DenialAnalyzer` → `DenialAnalysis` |
| Appeal letter drafting, editing and download | ✅ Done | `AppealLetterGenerator`, Step 4 |
| Typed and validated LLM output | ✅ Done | Pydantic models + `PydanticOutputParser` |
| Configurable model | ✅ Done | `GROQ_MODEL` |
| LLM observability | ✅ Done (optional) | Langfuse `CallbackHandler` |
| Alternative implementations | ✅ Done | Gemini version, agentic tool-workflow version |
| Sample data | ✅ Done | `samples/sample_denial_letter.pdf` (fictional) |
| Automated tests and CI | ✅ Done | `tests/`, GitHub Actions |
| Cloud deployment | ✅ Ready | Streamlit Community Cloud (see above) |
| OCR for scanned PDFs | ❌ Not yet | See next steps |
| PHI de-identification, auth, audit log | ❌ Not yet | Needed before using real patient data |
| Persistence and batch processing | ❌ Not yet | Single session, single claim at a time |

## Limitations & next steps

- PyPDF2 reads text only, so **scanned/image PDFs need OCR**, which is not implemented yet.
- Validation reads only the first 3,000 characters of the document.
- Appeal letters are drafts and need human review before submission.
- Possible next steps: OCR, X12 835/837 (EDI) file input, payer-specific letter templates, a CARC/RARC code lookup, batch processing, and a PHI de-identification step before LLM calls.

---

## Recent updates

- **Main app renamed** from `claims_denial_groq_llama.py` to `claims_denial_main.py`. Use `streamlit run claims_denial_main.py`.
- **New default model.** Groq retired `llama-3.3-70b-versatile` and `llama-3.1-8b-instant`, so all apps now default to `openai/gpt-oss-120b`. You can change it with the `GROQ_MODEL` environment variable.
- **Unused EDI parser removed** from the main app and the Gemini version. X12 835/837 input is listed under next steps.
- **Copy to clipboard** now opens an expandable code block with Streamlit's built-in copy icon.
- **Sample letter added:** a fictional denial letter PDF in `samples/`, plus the script that generates it.
- **Tests added:** offline pytest tests for PDF extraction and the data models, with `requirements-dev.txt` and `pytest.ini`.
- **Setup files added:** `.env.example` (a template; no keys are committed), MIT `LICENSE`, `.gitattributes`, a tighter `.gitignore`, and a cleaned-up `requirements.txt` without unused pandas and dateutil.
- **README** now has architecture diagrams and a screenshot.
- **Streamlit Cloud ready.** There are deploy instructions, a secrets template, and messages that point to `.env` or Secrets. The sidebar now warns up front when `GROQ_API_KEY` is missing.
- **Langfuse status fixed.** The sidebar used to say "Active" even when no Langfuse keys were set. Tracing now turns on only when both keys are present.
- **Pinned dependencies.** `requirements.txt` now has version bounds, and the agentic version uses `ddgs`, the renamed `duckduckgo-search`.
- **CI.** A GitHub Actions workflow runs the tests on every push and pull request.

---

## License

[MIT](LICENSE)

## Disclaimer

This project is for demonstration and educational use. It does not provide medical, legal, or billing advice, and AI-generated output may be inaccurate.
