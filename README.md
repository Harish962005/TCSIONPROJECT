# ComplianceAI — Student Project
### AI-Driven Compliance Intelligence System

---

## What it does
Upload any regulatory or policy PDF and the app will:
- Extract all clauses automatically
- Classify each clause as **low / medium / high / critical** risk
- Generate a plain-English **summary with recommendations**
- Answer **natural language questions** about the document
- Let you filter and **download** all results as CSV

---

## Setup (run once)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the app
streamlit run app.py
```

That's it. The app opens at http://localhost:8501

---

## Optional: Use your trained model
If you completed the training notebook, place `compliance_model.pkl`
in the same folder as `app.py`. The app will auto-detect and load it.
Without it, the app uses rule-based classification (still works fine).

---

## Project Structure
```
├── app.py                  ← Streamlit application (this file)
├── requirements.txt        ← Python dependencies
├── compliance_dataset.csv  ← Training dataset (100 rows)
├── compliance_training.ipynb ← Model training notebook
└── compliance_model.pkl    ← Trained model (after running notebook)
```

---

## Technologies Used
| Layer | Tool |
|-------|------|
| Interface | Streamlit |
| NLP | NLTK, sentence-transformers |
| ML Models | scikit-learn |
| PDF Reading | pdfplumber |
| Embeddings | all-MiniLM-L6-v2 |
| Similarity | Cosine similarity |

---

## How it works (for the report)

1. **PDF Extraction** — pdfplumber reads text from each page
2. **Sentence Splitting** — regex splits text into individual clauses
3. **Text Cleaning** — lowercase, remove noise, lemmatize
4. **Classification** — trained ML model (or rule-based fallback) assigns risk_level and importance to each clause
5. **Semantic Search** — sentence-transformers encodes the query and all clauses into vectors; cosine similarity finds the most relevant match
6. **Summary Generation** — counts and aggregates results into a structured report

---

*Built as a fresher project to demonstrate end-to-end NLP and ML pipeline.*
