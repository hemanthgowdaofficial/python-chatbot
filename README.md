# 🐍 Python QA Chatbot & Technical Assistant

An AI-powered, natural language question-answering assistant for Python developers, students, and interview preparation. Built with a decoupled **Modular Backend Service Layer**, an **Inverted Index TF-IDF Retrieval Engine**, and a sleek **Streamlit Frontend**.

---

## ✨ Features

- **⚡ Sub-20ms Low-Latency Retrieval**: In-memory vector space modeling using normalized TF-IDF and sparse Cosine Similarity.
- **🎯 Hybrid Matching Algorithm**: Blends Vector Similarity ($75\%$), Jaccard Keyword Overlap ($15\%$), and Typo Tolerance ($10\%$).
- **📚 16+ Core Python Domains**: Covers Data Types, OOP, Concurrency, GIL, AsyncIO, Memory Management/GC, Dunder Methods, and Exception Handling.
- **💡 Smart Topic Recommender & Fallbacks**: Automatically suggests relevant topics when confidence is low or when exploring related concepts.
- **📊 Real-time Performance Metrics**: Displays latency benchmarks, match rates, and active session analytics.
- **🎨 Modern Interactive UI**: Built with Streamlit, custom badges, code highlighting, and quick suggestion chips.

---

## 🏛️ Project Architecture

```
Python chatbot/
├── backend.py            # NLP Retrieval Engine, Knowledge Repository, Session & Analytics
├── app.py                # Streamlit UI & Presentation Layer
├── requirements.txt      # Project dependencies
├── .gitignore            # Excludes .venv, cache, and OS files
└── README.md             # Project documentation
```

---

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/<YOUR_USERNAME>/<YOUR_REPOSITORY_NAME>.git
cd "Python chatbot"
```

### 2. Create and Activate Virtual Environment
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Application

#### 🖥️ Launch Interactive Streamlit Web Interface:
```bash
streamlit run app.py
```

#### 🧪 Run Backend Self-Test Suite & CLI:
```bash
python backend.py --test
```

---

## 🧠 Retrieval Algorithm Details

1. **Preprocessing**: Alphanumeric tokenization, case-folding, and stopword elimination.
2. **Indexing**: Inverted index building with Smooth Inverse Document Frequency:
   $$\text{IDF}(t) = \ln\left(\frac{N + 1}{\text{DF}(t) + 1}\right) + 1$$
3. **Vectorization**: Sublinear term frequency scaling and L2 normalization:
   $$\text{TF-IDF}(t, d) = (1 + \ln(\text{TF}(t, d))) \times \text{IDF}(t)$$
4. **Scoring**:
   $$\text{Score} = (\text{CosineSim} \times 0.75) + (\text{JaccardKeyword} \times 0.15) + (\text{FuzzyTypo} \times 0.10)$$

---

## 📄 License
This project is open source and available under the [MIT License](LICENSE).
