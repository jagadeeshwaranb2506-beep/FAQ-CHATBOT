# NovaTech FAQ Chatbot (NLTK + Cosine Similarity)

An NLP-powered FAQ chatbot with a localhost web server and responsive HTML chat interface (`index.html`).

## Features
- **Curated FAQ Knowledge Base (`faqs.json`)**: 24 product & customer support FAQs across 5 categories (`Orders & Shipping`, `Returns & Warranty`, `Payments & Pricing`, `Technical Support`, `Account & Security`).
- **NLTK Text Preprocessing (`faq_engine.py`)**: Expands contractions, normalizes text, tokenizes via `nltk.word_tokenize`, filters English stopwords (preserving negations like `not`/`no`), and lemmatizes with `WordNetLemmatizer`.
- **Cosine Similarity & Intent Matching**: Vectorizes preprocessed FAQs and user queries with scikit-learn `TfidfVectorizer` (unigrams + bigrams) and ranks answers using cosine similarity + token coverage.
- **Chat UI & Localhost Server (`index.html`, `app.py`)**: Modern interactive chat UI served on `http://127.0.0.1:5000/`, complete with category filtering, quick-ask chips, an inspectable NLTK preprocessing dropdown, and live FAQ creation.

## Setup & Run Locally

1. **Activate virtual environment & install dependencies** (if not already installed):
   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. **Download NLTK data into `./nltk_data`** (one-time):
   ```powershell
   .\.venv\Scripts\python.exe -c "from faq_engine import ensure_nltk_resources; print(ensure_nltk_resources(True))"
   ```

3. **Start the localhost server**:
   ```powershell
   .\.venv\Scripts\python.exe app.py
   ```
   Then open **http://127.0.0.1:8080/** (or **http://localhost:8080/**) in your browser.

4. **Optional CLI mode**:
   ```powershell
   .\.venv\Scripts\python.exe app.py --cli
   ```

## Run Tests
```powershell
.\.venv\Scripts\python.exe -m unittest test_chatbot.py -v
```
