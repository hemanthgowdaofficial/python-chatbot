# Python QA Chatbot

A lightweight, standalone question-answering assistant for Python developers, learners, and technical interview preparation.

Built with a modular Python backend and an interactive Streamlit frontend. Rather than relying on heavy external LLM APIs, this project implements a custom NLP retrieval pipeline (TF-IDF vector space model, cosine similarity, and keyword boosting) using standard library utilities for near-instant responses.

---

## Why I Built This

When preparing for Python interviews or revising concepts (like generators, decorators, GIL, and memory management), searching through lengthy documentation can be slow. I wanted to build a self-contained, responsive tool that:
1. Answers core Python questions with concise explanations and working code snippets.
2. Runs locally with minimal dependencies (only `streamlit` required).
3. Demonstrates how classical Information Retrieval (IR) and NLP techniques work under the hood without third-party NLP frameworks.

---

## Features

- **Custom Retrieval Engine**: Implemented TF-IDF indexing and sparse cosine similarity from scratch using Python's `math`, `re`, and standard collections.
- **Hybrid Matching**: Combines vector similarity with exact alias matching, keyword overlap (Jaccard), and fuzzy string comparison for typo tolerance.
- **Comprehensive Knowledge Base**: Covers 16+ core Python topics including OOP, Concurrency, AsyncIO, Memory Management/GC, Dunder Methods, and Error Handling.
- **Decoupled Architecture**: Clean separation between the core service layer (`backend.py`) and the UI layer (`app.py`).
- **Interactive UI**: Streamlit interface with category filters, suggested topic chips, code formatting, and chat history.
- **Built-in Self Tests**: Includes an automated verification suite to validate retrieval accuracy and query latency.

---

## Project Structure

```text
Python chatbot/
├── backend.py        # Core NLP engine, knowledge repository, session & analytics
├── app.py            # Streamlit web application & user interface
├── requirements.txt  # Project dependencies (streamlit)
├── .gitignore        # Standard Git ignore rules
└── README.md         # Documentation
```

---

## How It Works

```
[ User Query ]
       │
       ▼
 1. Conversational Intent Check (Greetings, Help, Bye)
       │ (if not conversational)
       ▼
 2. Exact Alias Lookup (O(1) fast-path for common aliases)
       │ (if not exact alias)
       ▼
 3. Tokenization & Normalization (Lowercasing, symbol handling, stopword removal)
       │
       ▼
 4. TF-IDF Vectorization (Document frequency weighting & L2 normalization)
       │
       ▼
 5. Hybrid Scoring (Cosine Similarity + Keyword Overlap + Typo Check)
       │
       ▼
 6. Confidence Thresholding ──► [ Matched Answer + Code ] OR [ Fallback Suggestions ]
```

### Retrieval Breakdown
- **Tokenization**: Normalizes query terms while preserving Python-specific tokens like `*args`, `**kwargs`, and `__init__`.
- **TF-IDF & Cosine Similarity**: Computes term frequency weights against indexed knowledge documents and calculates vector similarity.
- **Keyword & Typo Boosting**: Adds weight when critical keywords overlap or when minor spelling mistakes occur.
- **Confidence Gate**: If the top score falls below the confidence threshold, the bot gracefully suggests related topics instead of returning incorrect answers.

---

## Getting Started

### 1. Prerequisites
- Python 3.10 or higher
- pip

### 2. Installation

Clone the repository and install dependencies:

```bash
# Clone repository
git clone https://github.com/<your-username>/<repo-name>.git
cd "Python chatbot"

# Create a virtual environment (recommended)
python -m venv .venv

# Activate virtual environment
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

# Install requirements
pip install -r requirements.txt
```

### 3. Running the App

#### Web Interface (Streamlit)
```bash
streamlit run app.py
```
Open your browser and navigate to `http://localhost:8501`.

#### Terminal / CLI Mode
You can also chat directly via the terminal:
```bash
python backend.py
```

#### Run Verification Tests
To run the automated retrieval and latency tests:
```bash
python backend.py --test
```

---

## Example Queries to Try

- *"What is the difference between a list and a tuple?"*
- *"How do decorators work in Python?"*
- *"Explain the Global Interpreter Lock (GIL)."*
- *"What are *args and **kwargs?"*
- *"How does asyncio work?"*
- *"Memory management and garbage collection"*

---

## Design Choices & Trade-offs

- **Why Custom TF-IDF over LLMs?**  
  For a curated domain of technical questions, an in-memory vector retrieval approach gives deterministic answers in <15ms with zero API costs, no network latency, and complete privacy.
- **Separation of Concerns:**  
  `backend.py` contains all business logic, NLP methods, and data models (`KnowledgeItem`, `QueryResponse`, `ChatMessage`). `app.py` only handles presentation and session state. This makes it easy to swap the frontend (e.g., FastAPI or CLI) without changing the core engine.

---

## Future Enhancements

- [ ] Add JSON/SQLite persistence for dynamic knowledge base updates.
- [ ] Support export of chat transcripts to Markdown/PDF.
- [ ] Add quiz mode for technical interview practice.

---

## License

Distributed under the MIT License.
