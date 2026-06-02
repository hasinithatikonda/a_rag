# Advanced Domain-Specific RAG Chatbot with Observability

This repository implements a production-ready, domain-specific Advanced Retrieval-Augmented Generation (RAG) chatbot using Streamlit, LangChain, ChromaDB, Groq, and LangSmith.

## Core Features

- **Document Processing**: Ingests PDF, DOCX, and TXT documents, chunking them recursively with optimal character overlaps.
- **Persistent Vector Database**: Stores document embeddings using local `sentence-transformers/all-MiniLM-L6-v2` embeddings in a persistent ChromaDB instance.
- **Semantic Reranking**: Reranks top retrieved chunks using a local Cross-Encoder (`ms-marco-MiniLM-L-6-v2`) to provide highly relevant context chunks with exact relevance scores.
- **Context-Aware LLM Response Generation**: Leverages Groq models (e.g. `llama-3.3-70b-versatile`) to formulate natural, factual, citation-enabled answers with source references.
- **LangSmith Tracing & Evaluation**: Tracks runs in real-time, features an automated test generator to create synthetic QA evaluation datasets from indexed documents, and logs evaluation feedback (Hit Rate, MRR, Faithfulness, Relevance, Correctness, Context Recall) which are then retrieved and rendered in an interactive Plotly dashboard.

---

## Directory Structure

```
├── .streamlit/
│   └── config.toml         # Custom dark theme configuration for Streamlit
├── src/
│   ├── __init__.py
│   ├── config.py           # Safe environment & secrets manager
│   ├── logger.py           # Console and file logger
│   ├── document_processor.py # PDF/DOCX/TXT loader and text splitter
│   ├── vector_store.py     # ChromaDB wrapper
│   ├── reranker.py         # Cross-encoder semantic scorer
│   ├── rag_chain.py        # Conversational RAG pipeline
│   └── evaluator.py        # LangSmith QA evaluator and metric generator
├── .env.example            # Environment configuration template
├── app.py                  # Main Streamlit Web Application
├── render.yaml             # Render deployment configuration blueprint
├── requirements.txt        # Python package dependencies
└── test_rag.py             # Ingestion & retrieval pipeline test runner
```

---

## Local Setup & Installation

### Prerequisites
- Python 3.10 or higher.
- A free **Groq** API key (get it from [console.groq.com](https://console.groq.com)).
- A free **LangSmith** API key (get it from [smith.langchain.com](https://smith.langchain.com)).

### Step 1: Clone and Initialize
```powershell
# Navigate into the project folder
cd a_rag

# Create a virtual environment
python -m venv venv

# Activate the virtual environment
# On Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# On macOS/Linux:
source venv/bin/activate
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Configure Environment Variables
Copy `.env.example` to a new file named `.env`:
```bash
cp .env.example .env
```
Open `.env` and fill in your actual API credentials:
```env
GROQ_API_KEY=
LANGCHAIN_API_KEY=
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT=advanced-rag-chatbot
```
*Note: Your secret values will be loaded securely by Python and are never exposed anywhere in the Streamlit UI.*

### Step 4: Run Verification Tests
```bash
python test_rag.py
```
This runs a local mock document ingestion, database indexing, and retrieval search to verify everything functions properly.

### Step 5: Start Streamlit App
```bash
streamlit run app.py
```
Open your browser and navigate to `http://localhost:8501`.

---

## Deployment Instructions

This repository is pre-configured and ready to deploy on both Streamlit Community Cloud and Render.

### Option A: Streamlit Community Cloud (Recommended)
1. Commit and push your code to a public/private GitHub repository.
2. Visit [share.streamlit.io](https://share.streamlit.io/) and log in with your GitHub account.
3. Click **New App**, select your repository, branch, and set the entry file to `app.py`.
4. Expand the **Advanced settings** section.
5. In the **Secrets** text area, paste your environment variables in TOML format:
   ```toml
   GROQ_API_KEY = 
   LANGCHAIN_API_KEY = 
   LANGCHAIN_TRACING_V2 = "true"
   LANGCHAIN_PROJECT = "advanced-rag-chatbot"
   ```
6. Click **Deploy**. Streamlit Cloud will install packages from `requirements.txt` and run the app.

### Option B: Render Deployment
1. Connect your GitHub repository to your [Render](https://render.com/) dashboard.
2. Render will automatically detect the `render.yaml` configuration file and offer to create a Blueprint.
3. During setup, fill in the required environment variables:
   - `GROQ_API_KEY` (secret)
   - `LANGCHAIN_API_KEY` (secret)
4. Click **Deploy**. Render will spin up a Python web service running Streamlit bound to the designated dynamic port.
