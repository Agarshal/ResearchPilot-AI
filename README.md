# ResearchPilot AI 📚🤖

A locally hosted AI research-paper assistant built using **Retrieval-Augmented Generation (RAG)**. ResearchPilot AI helps users explore research papers, retrieve relevant passages, ask questions, and inspect the evidence behind generated answers.

> **Note:** This repository does not include research-paper PDFs. Users must provide their own PDFs and ensure they have permission to use them.

## ✨ Features

- **Multi-PDF Upload:** Upload and index multiple research papers through the Gradio interface.
- **PDF Text Extraction:** Extract text page by page while preserving source filenames and page numbers.
- **Text Chunking:** Split documents into overlapping chunks for effective retrieval.
- **Semantic Search:** Generate embeddings using Sentence Transformers and search with FAISS.
- **Hybrid Retrieval:** Combine semantic similarity and keyword overlap to retrieve relevant passages.
- **Local LLM Integration:** Generate answers using Qwen2.5 3B through Ollama.
- **Source-Aware Answers:** Provide source and page citations alongside generated responses.
- **Evidence Inspection:** Inspect the retrieved passages used to generate answers.
- **Structured Responses:** Organize answers into Answer, Evidence, and Limitations sections.
- **Evaluation:** Test retrieval, citations, response structure, selected concepts, and unsupported questions.

## 🏗️ Architecture

```text
             Research PDFs
                  |
                  v
          PDF Text Extraction
                  |
                  v
           Text Chunking
                  |
                  v
          Sentence Embeddings
        all-MiniLM-L6-v2
                  |
                  v
              FAISS
           Vector Index
                  |
                  v
         Hybrid Retrieval
       Semantic + Keyword
                  |
                  v
         Retrieved Evidence
                  |
                  v
          Ollama - Qwen2.5
                  |
                  v
       Answer + Evidence
          + Limitations
                  |
                  v
          Gradio Interface
```

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Interface | Gradio |
| PDF Processing | PyMuPDF |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Database | FAISS |
| Numerical Computing | NumPy |
| Local LLM Runtime | Ollama |
| Language Model | Qwen2.5 3B |
| HTTP Requests | Requests |

## 📁 Project Structure

```text
ResearchPilot-AI/
│
├── app/
│   ├── document_loader.py
│   ├── evaluate.py
│   ├── inspect_paper.py
│   ├── rag.py
│   ├── retrieval.py
│   ├── test_embeddings.py
│   └── ui.py
│
├── data/
│   └── papers/
│       └── (Add your research PDFs here)
│
├── inspect_chunks.py
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.10 or newer
- Git
- Ollama
- Internet connection for installing dependencies and downloading models

### 1. Clone the Repository

```bash
git clone https://github.com/Agarshal/ResearchPilot-AI.git
cd ResearchPilot-AI
```

### 2. Create a Virtual Environment

```powershell
python -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install gradio pymupdf sentence-transformers faiss-cpu numpy requests
```

### 4. Set Up Ollama

Download and install Ollama:

https://ollama.com/

Pull the Qwen2.5 3B model:

```bash
ollama pull qwen2.5:3b
```

Ensure Ollama is running before launching ResearchPilot AI.

The application communicates with the local Ollama service at:

```text
http://localhost:11434
```

### 5. Add a Research Paper

The application currently expects a default PDF at:

```text
data/papers/federated_learning.pdf
```

Create the directory if necessary:

```powershell
New-Item -ItemType Directory -Force data\papers
```

Place a research PDF that you are permitted to use at that location, or change the `DEFAULT_PDF` setting in `app/ui.py` to match your chosen filename.

**Important:** Research papers are intentionally excluded from this repository. Use documents you own, are licensed to redistribute, or are otherwise permitted to use.

## 🚀 Running the Application

With the virtual environment activated and Ollama running:

```powershell
python app\ui.py
```

Open the local Gradio URL displayed in your terminal. Typically:

```text
http://127.0.0.1:7860
```

### How to Use

1. Launch ResearchPilot AI.
2. Upload one or more research PDFs.
3. Click **Index uploaded papers**.
4. Wait for the indexing confirmation.
5. Ask questions about your research papers.
6. Inspect the retrieved evidence and citations.

**Collection behavior:** Indexing uploaded PDFs replaces the currently active collection. Upload all papers you want to search together before indexing. The active index is stored in memory and is rebuilt when the application restarts.

## 🧪 Evaluation

Run the evaluation script:

```powershell
python app\evaluate.py
```

The development evaluation suite checks:

- Expected-page retrieval
- Answer, Evidence, and Limitations structure
- Citation matching
- Selected FES and partial-work concepts
- Handling of unsupported questions

### Development Evaluation Results

| Evaluation | Result |
|---|---:|
| Expected-page Retrieval | 3/3 |
| Structure and Citation Checks | 5/5 |
| Concept Heuristics | 3/3 |
| Missing-Evidence Acknowledgement | 2/2 |

**Evaluation disclaimer:** These results come from a small, manually prepared development test set. They are not a comprehensive benchmark. Citation matching verifies source and page identity, not whether every cited passage fully supports every claim. Generated answers should be checked against the original research papers.

## ⚠️ Current Limitations

- A default research PDF must be supplied before startup unless the default path is changed.
- Uploaded collections replace the active collection rather than being permanently saved.
- The active search index is not persisted between application restarts.
- Retrieval quality can vary depending on document content and question wording.
- Citation matching does not guarantee complete factual correctness.
- Cross-paper comparisons may omit details when relevant evidence is not retrieved.
- Scanned PDFs may require OCR, which is not included in the standard extraction pipeline.
- The application is locally hosted and does not include public deployment, authentication, or persistent user storage.

## 🔒 Privacy

ResearchPilot AI uses a local Ollama service for answer generation. Documents are processed by the local application, while
