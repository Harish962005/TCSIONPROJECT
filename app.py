import streamlit as st
import pickle
import re
import os
import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import Counter


import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

try:
    import pdfplumber
    PDF_BACKEND = "pdfplumber"
except ImportError:
    PDF_BACKEND = None

try:
    from PyPDF2 import PdfReader
    PDF_BACKEND = PDF_BACKEND or "pypdf2"
except ImportError:
    pass

# ── Sentence Transformers ─────────────────────────────────
try:
    from sentence_transformers import SentenceTransformer
    ST_AVAILABLE = True
except ImportError:
    ST_AVAILABLE = False

# ─────────────────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ComplianceAI",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
}

/* ── sidebar ── */
[data-testid="stSidebar"] {
    background: #0f172a;
    border-right: 1px solid #1e293b;
}
[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
[data-testid="stSidebar"] .stFileUploader label { color: #94a3b8 !important; }
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 { color: #f1f5f9 !important; }

/* ── main bg ── */
.stApp { background: #f8fafc; }

/* ── top banner ── */
.top-banner {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
    color: white;
    padding: 1.6rem 2rem 1.4rem;
    border-radius: 12px;
    margin-bottom: 1.5rem;
    display: flex;
    align-items: center;
    gap: 1rem;
}
.top-banner h1 { margin: 0; font-size: 1.7rem; font-weight: 600; letter-spacing: -0.5px; }
.top-banner p  { margin: 0; font-size: 0.85rem; color: #94a3b8; }

/* ── cards ── */
.card {
    background: white;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 1rem;
}
.card-title {
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #64748b;
    margin-bottom: 0.5rem;
}

/* ── risk badges ── */
.badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}
.badge-critical { background: #fef2f2; color: #b91c1c; border: 1px solid #fca5a5; }
.badge-high     { background: #fff7ed; color: #c2410c; border: 1px solid #fdba74; }
.badge-medium   { background: #fefce8; color: #a16207; border: 1px solid #fde047; }
.badge-low      { background: #f0fdf4; color: #166534; border: 1px solid #86efac; }

/* ── sentence cards ── */
.sent-card {
    background: white;
    border-left: 4px solid #e2e8f0;
    border-radius: 0 8px 8px 0;
    padding: 0.8rem 1rem;
    margin: 0.5rem 0;
    font-size: 0.88rem;
    line-height: 1.6;
    color: #1e293b;
}
.sent-card.critical { border-left-color: #dc2626; }
.sent-card.high     { border-left-color: #ea580c; }
.sent-card.medium   { border-left-color: #ca8a04; }
.sent-card.low      { border-left-color: #16a34a; }

/* ── qa box ── */
.qa-answer {
    background: #f0f9ff;
    border: 1px solid #bae6fd;
    border-radius: 8px;
    padding: 1rem 1.2rem;
    font-size: 0.9rem;
    line-height: 1.7;
    color: #0c4a6e;
    margin-top: 0.5rem;
}

/* ── summary box ── */
.summary-box {
    background: #fafaf9;
    border: 1px solid #e7e5e4;
    border-radius: 8px;
    padding: 1rem 1.2rem;
    font-size: 0.88rem;
    line-height: 1.75;
    color: #292524;
    white-space: pre-wrap;
}

/* ── metric boxes ── */
.metric-row { display: flex; gap: 1rem; margin-bottom: 1rem; }
.metric-box {
    flex: 1;
    background: white;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 1rem;
    text-align: center;
}
.metric-box .num { font-size: 2rem; font-weight: 600; color: #0f172a; }
.metric-box .lbl { font-size: 0.75rem; color: #64748b; margin-top: 2px; }

/* ── tab look ── */
[data-baseweb="tab"] { font-family: 'IBM Plex Sans', sans-serif !important; }

/* ── buttons ── */
.stButton > button {
    background: #0f172a;
    color: white;
    border: none;
    border-radius: 7px;
    font-family: 'IBM Plex Sans', sans-serif;
    font-weight: 500;
}
.stButton > button:hover { background: #1e3a5f; }

/* hide default streamlit footer */
footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_embedder():
    if ST_AVAILABLE:
        return SentenceTransformer("all-MiniLM-L6-v2")
    return None


@st.cache_data
def load_model():
    if os.path.exists("compliance_model.pkl"):
        with open("compliance_model.pkl", "rb") as f:
            return pickle.load(f)
    return None


stop_words  = set(stopwords.words("english"))
lemmatizer  = WordNetLemmatizer()
compliance_keep = {"must", "not", "required", "shall", "prohibited",
                   "all", "any", "before", "within", "under", "without"}
stop_words  = stop_words - compliance_keep


def clean_text(text: str) -> str:
    text   = text.lower()
    text   = re.sub(r"[^a-z\s]", " ", text)
    text   = re.sub(r"\s+", " ", text).strip()
    tokens = [lemmatizer.lemmatize(t) for t in text.split()
              if t not in stop_words and len(t) > 2]
    return " ".join(tokens)


def extract_text_from_pdf(uploaded_file) -> str:
    """Extract raw text from a PDF upload."""
    text = ""
    if PDF_BACKEND == "pdfplumber":
        import pdfplumber
        with pdfplumber.open(uploaded_file) as pdf:
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    text += t + "\n"
    elif PDF_BACKEND == "pypdf2":
        reader = PdfReader(uploaded_file)
        for page in reader.pages:
            t = page.extract_text()
            if t:
                text += t + "\n"
    else:
        st.error("No PDF library found. Run:  pip install pdfplumber")
    return text.strip()


def split_sentences(text: str):
    """Simple sentence splitter — no punkt dependency."""
    raw = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in raw if len(s.strip()) > 30]


# ── Rule-based risk classifier (fallback when no model) ──
CRITICAL_KW = ["prohibited", "criminal", "penalty", "violation", "breach",
               "must not", "illegal", "fraud", "immediately", "mandatory"]
HIGH_KW     = ["must", "required", "shall", "comply", "enforce", "report",
               "disclose", "obtain", "verify", "audit"]
MEDIUM_KW   = ["should", "recommended", "notify", "document", "review",
               "assess", "maintain", "update"]

def rule_risk(text: str) -> str:
    t = text.lower()
    if any(k in t for k in CRITICAL_KW):
        return "critical"
    if any(k in t for k in HIGH_KW):
        return "high"
    if any(k in t for k in MEDIUM_KW):
        return "medium"
    return "low"


def rule_importance(text: str) -> str:
    t = text.lower()
    finance = ["fine", "penalty", "fee", "sanction", "lawsuit"]
    ops     = ["must", "required", "shall", "mandatory"]
    info    = ["should", "recommend", "consider", "may"]
    if any(k in t for k in finance):
        return "critical"
    if any(k in t for k in ops):
        return "high"
    if any(k in t for k in info):
        return "medium"
    return "low"


def classify_sentence(sentence: str, artifacts=None, embedder=None):
    if artifacts and embedder:
        cleaned  = clean_text(sentence)
        emb      = embedder.encode([cleaned])
        risk_enc = artifacts["model_risk"].predict(emb)[0]
        risk     = artifacts["label_encoder"].inverse_transform([risk_enc])[0]
        imp      = rule_importance(sentence)
    else:
        risk = rule_risk(sentence)
        imp  = rule_importance(sentence)
    return risk, imp


def domain_detect(text: str) -> str:
    t = text.lower()
    scores = {
        "Banking":    sum(t.count(k) for k in ["bank", "loan", "credit", "aml", "fincen", "wire transfer"]),
        "Healthcare": sum(t.count(k) for k in ["patient", "hipaa", "clinical", "hospital", "medical", "fda"]),
        "Insurance":  sum(t.count(k) for k in ["insurer", "policy", "claim", "premium", "coverage", "actuar"]),
        "Technology": sum(t.count(k) for k in ["gdpr", "data", "software", "cyber", "privacy", "digital"]),
    }
    top = max(scores, key=scores.get)
    return top if scores[top] > 0 else "General"


RISK_COLOR = {"critical": "#dc2626", "high": "#ea580c",
              "medium": "#ca8a04", "low": "#16a34a"}

RISK_ORDER = {"critical": 4, "high": 3, "medium": 2, "low": 1}


def badge_html(label: str) -> str:
    return f'<span class="badge badge-{label}">{label}</span>'


def analyse_document(text: str, artifacts=None, embedder=None):
    sentences = split_sentences(text)
    results   = []
    for s in sentences:
        risk, imp = classify_sentence(s, artifacts, embedder)
        results.append({
            "sentence"  : s,
            "risk_level": risk,
            "importance": imp,
        })
    return pd.DataFrame(results)


def extract_obligations(df: pd.DataFrame) -> list:
    """Pull out sentences that contain actual obligations (must/shall/required)."""
    obligation_kw = ["must", "shall", "required", "prohibited", "mandatory",
                     "must not", "are required", "is required"]
    obs = []
    for _, row in df.iterrows():
        t = row["sentence"].lower()
        if any(k in t for k in obligation_kw):
            obs.append(row)
    return obs


def extract_deadlines(df: pd.DataFrame) -> list:
    """Find clauses that mention specific timeframes."""
    deadline_pattern = re.compile(
        r'\b(\d+\s*(day|days|hour|hours|year|years|month|months|week|weeks)'
        r'|within\s+\d+|immediately|annually|quarterly|monthly|72 hour|30 day|7 day)\b',
        re.IGNORECASE
    )
    matches = []
    for _, row in df.iterrows():
        if deadline_pattern.search(row["sentence"]):
            matches.append(row)
    return matches


def build_recommendations(df: pd.DataFrame, domain: str) -> list:
    """Generate recommendations that are specific to what's actually in the document."""
    recs = []
    sentences_lower = " ".join(df["sentence"].str.lower().tolist())

    # Check what's actually in the document and give relevant advice
    if "breach" in sentences_lower or "data breach" in sentences_lower:
        recs.append("Set up an incident response plan — this document contains breach notification obligations with specific timeframes.")

    if "consent" in sentences_lower:
        recs.append("Review all consent mechanisms — explicit consent is required before data collection or certain procedures.")

    if "training" in sentences_lower or "staff" in sentences_lower:
        recs.append("Schedule mandatory staff training sessions as this document requires periodic compliance training.")

    if "report" in sentences_lower or "filing" in sentences_lower or "sar" in sentences_lower:
        recs.append("Create a reporting calendar — several clauses require periodic filings or regulatory reports.")

    if "encrypt" in sentences_lower or "secure" in sentences_lower:
        recs.append("Conduct a technical security audit to verify encryption and data storage requirements are met.")

    if "audit" in sentences_lower or "record" in sentences_lower or "retain" in sentences_lower:
        recs.append("Establish a document retention policy — this document specifies minimum record-keeping periods.")

    if "license" in sentences_lower or "licens" in sentences_lower or "approved" in sentences_lower:
        recs.append("Verify all licences and approvals are current and filed with the relevant regulatory authority.")

    if "penalty" in sentences_lower or "fine" in sentences_lower or "violation" in sentences_lower:
        recs.append("Prioritise the critical-risk clauses — this document carries explicit financial penalties for non-compliance.")

    
    domain_recs = {
        "Banking"    : "Assign an AML officer to review all transaction monitoring and reporting obligations.",
        "Healthcare" : "Appoint a Privacy Officer if not already in place — this document requires HIPAA-level oversight.",
        "Insurance"  : "Review all claims handling SLAs against current operational timelines.",
        "Technology" : "Conduct a GDPR/data protection impact assessment before processing personal data.",
    }
    if domain in domain_recs:
        recs.append(domain_recs[domain])

    
    recs.append("Assign each obligation to a responsible team member with a clear deadline.")
    recs.append("Schedule a quarterly review of this document — regulations change frequently.")

    return recs[:6]   # return max 6


def generate_summary(df: pd.DataFrame, domain: str) -> dict:
    """
    Returns a dict with structured sections instead of a plain string.
    Each section is rendered separately in the UI.
    """
    total    = len(df)
    if total == 0:
        return {}

    critical = int((df["risk_level"] == "critical").sum())
    high     = int((df["risk_level"] == "high").sum())
    medium   = int((df["risk_level"] == "medium").sum())
    low      = int((df["risk_level"] == "low").sum())

    # Overallrisk verdict
    if critical > 0:
        verdict      = "CRITICAL"
        verdict_note = f"This document contains {critical} critical obligation(s) requiring immediate attention."
        verdict_color= "#dc2626"
    elif high > total * 0.25:
        verdict      = "HIGH"
        verdict_note = f"{high} out of {total} clauses are high-risk obligations that need action."
        verdict_color= "#ea580c"
    elif medium > total * 0.4:
        verdict      = "MEDIUM"
        verdict_note = "Mostly operational requirements. Review recommended before implementation."
        verdict_color= "#ca8a04"
    else:
        verdict      = "LOW"
        verdict_note = "Document appears routine with mostly informational clauses."
        verdict_color= "#16a34a"

    
    obligations = extract_obligations(df)
    deadlines   = extract_deadlines(df)
    recs        = build_recommendations(df, domain)

    # Top critical sentences
    top_critical = df[df["risk_level"] == "critical"]["sentence"].head(4).tolist()
    top_high     = df[df["risk_level"] == "high"]["sentence"].head(3).tolist()

    return {
        "domain"        : domain,
        "total"         : total,
        "critical"      : critical,
        "high"          : high,
        "medium"        : medium,
        "low"           : low,
        "verdict"       : verdict,
        "verdict_note"  : verdict_note,
        "verdict_color" : verdict_color,
        "top_critical"  : top_critical,
        "top_high"      : top_high,
        "obligations"   : [r["sentence"] for r in obligations[:5]],
        "deadlines"     : [r["sentence"] for r in deadlines[:5]],
        "recommendations": recs,
    }


# ─────────────────────────────────────────────────────────
#  Q&A ENGINE
#  Step 1 — semantic search picks the top relevant clauses
#  Step 2 — Anthropic API writes a plain-English answer
#           grounded only in those clauses
# ─────────────────────────────────────────────────────────
import requests as _requests

def retrieve_relevant_clauses(question: str, df: pd.DataFrame, embedder=None, top_k: int = 5) -> list:
    """Find the most relevant clauses for a question using embeddings or keyword match."""
    if df.empty:
        return []

    sentences = df["sentence"].tolist()
    q_lower   = question.lower()

    # keyword pre-filter — keeps semantically close candidates
    kw_pool = [s for s in sentences
               if any(w in s.lower() for w in q_lower.split() if len(w) > 3)]

    if embedder and len(sentences) >= 2:
        pool     = kw_pool if len(kw_pool) >= 3 else sentences
        pool_emb = embedder.encode(pool)
        q_emb    = embedder.encode([question])
        sims     = cosine_similarity(q_emb, pool_emb)[0]
        top_idx  = np.argsort(sims)[::-1][:top_k]
        sources  = [pool[i] for i in top_idx if sims[i] > 0.12]
    else:
        sources = kw_pool[:top_k]

    return sources


def call_claude_api(question: str, clauses: list, domain: str) -> str:
    """
    Send the question + retrieved clauses to Claude and get a real plain-English answer.
    Uses the Anthropic API that is already available in the Streamlit environment.
    """
    if not clauses:
        return "I could not find any relevant clauses in the document for that question. Try rephrasing or ask about a specific term."

    # Build context from retrieved clauses
    context_lines = "\n".join([f"- {c}" for c in clauses])

    prompt = f"""You are a compliance assistant. A user has uploaded a {domain} policy document.
Based ONLY on the following extracted clauses from that document, answer the user's question clearly and concisely in plain English.
Do not make up anything. If the clauses do not contain enough information to answer, say so honestly.

EXTRACTED CLAUSES:
{context_lines}

USER QUESTION: {question}

Give a helpful, direct answer in 3-5 sentences. Mention specific details like timeframes, thresholds, or obligations if they appear in the clauses above."""

    try:
        response = _requests.post(
            "https://api.anthropic.com/v1/messages",
             headers={
        "Content-Type": "application/json",
        "x-api-key": "xxxxxxxxxxxxxx",
        "anthropic-version": "2023-06-01"
    },
            json={
                "model"     : "claude-sonnet-4-20250514",
                "max_tokens": 400,
                "messages"  : [{"role": "user", "content": prompt}],
            },
            timeout=20,
        )
        data = response.json()
        if "content" in data and data["content"]:
            return data["content"][0].get("text", "").strip()
        # surface API error message if present
        if "error" in data:
            return f"API error: {data['error'].get('message', 'Unknown error')}. Showing raw clauses below."
        return "Could not get a response from the AI. Showing raw clauses below."
    except Exception as e:
        return f"Connection error: {str(e)}. Showing raw clauses below."


def answer_question(question: str, df: pd.DataFrame, embedder=None, domain: str = "General") -> dict:
    sources = retrieve_relevant_clauses(question, df, embedder, top_k=5)

    if not sources:
        return {
            "answer" : "No relevant clauses found for that question. Try rephrasing or use a keyword from the document.",
            "sources": [],
        }

    ai_answer = call_claude_api(question, sources, domain)
    return {"answer": ai_answer, "sources": sources}


with st.sidebar:
    st.markdown("### 🛡️ ComplianceAI")
    st.markdown("---")
    st.markdown("**Upload Policy Document**")

    uploaded = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        help="Upload any regulatory or policy PDF",
    )

    st.markdown("---")
    st.markdown("**Model Status**")

    artifacts = load_model()
    embedder  = load_embedder() if ST_AVAILABLE else None

    if artifacts:
        st.success("✅ Trained model loaded")
    else:
        st.info("ℹ️ Using rule-based classifier\n(upload compliance_model.pkl to use trained model)")

    if embedder:
        st.success("✅ Sentence embedder ready")
    else:
        st.warning("⚠️ sentence-transformers not found\n(semantic search disabled)")

    st.markdown("---")
    st.markdown(
        "<small style='color:#475569'>ComplianceAI v1.0 · Student Project<br>Built with Streamlit + scikit-learn</small>",
        unsafe_allow_html=True,
    )



st.markdown("""
<div class="top-banner">
  <span style="font-size:2rem">🛡️</span>
  <div>
    <h1>Compliance Intelligence System</h1>
    <p>Upload a policy or regulatory PDF · Get risk analysis, summaries, and natural language Q&amp;A</p>
  </div>
</div>
""", unsafe_allow_html=True)

# ── No file uploaded — show instructions ─────────────────
if uploaded is None:
    st.markdown("""
    <div class="card">
      <div class="card-title">How to use</div>
      <ol style="font-size:0.9rem; line-height:2; color:#334155; margin:0; padding-left:1.2rem;">
        <li>Upload a <strong>PDF</strong> using the sidebar (any policy, regulation, or compliance document)</li>
        <li>The system extracts and analyses every clause automatically</li>
        <li>Browse the <strong>Dashboard</strong> for risk overview and charts</li>
        <li>Read <strong>Summaries &amp; Recommendations</strong> generated by AI</li>
        <li>Use <strong>Q&amp;A</strong> to ask questions in plain English</li>
        <li>View every clause with its <strong>risk label</strong> in the Clauses tab</li>
      </ol>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    for col, icon, title, desc in zip(
        [col1, col2, col3],
        ["📊", "💬", "📋"],
        ["Risk Analysis", "Natural Language Q&A", "AI Summary"],
        ["Classifies every clause as low / medium / high / critical",
         "Ask any question about the document in plain English",
         "Auto-generated summary with actionable recommendations"],
    ):
        col.markdown(f"""
        <div class="card" style="text-align:center; padding: 1.5rem 1rem;">
          <div style="font-size:2rem">{icon}</div>
          <div style="font-weight:600; margin:0.5rem 0; color:#0f172a">{title}</div>
          <div style="font-size:0.82rem; color:#64748b">{desc}</div>
        </div>
        """, unsafe_allow_html=True)
    st.stop()


# ── Extract text and run analysis ────────────────────────
with st.spinner("Reading PDF and analysing clauses..."):
    raw_text = extract_text_from_pdf(uploaded)
    if not raw_text:
        st.error("Could not extract text from this PDF. Try a different file.")
        st.stop()

    domain  = domain_detect(raw_text)
    df      = analyse_document(raw_text, artifacts, embedder)
    summary = generate_summary(df, domain)



tab1, tab2, tab3, tab4 = st.tabs([
    "📊  Dashboard",
    "📋  Summary & Recommendations",
    "💬  Q&A",
    "🗂️  All Clauses",
])


with tab1:
    total    = len(df)
    critical = int((df["risk_level"] == "critical").sum())
    high     = int((df["risk_level"] == "high").sum())
    medium   = int((df["risk_level"] == "medium").sum())
    low      = int((df["risk_level"] == "low").sum())

    # Metric row
    st.markdown(f"""
    <div class="metric-row">
      <div class="metric-box">
        <div class="num">{total}</div>
        <div class="lbl">Total Clauses</div>
      </div>
      <div class="metric-box" style="border-top:3px solid #dc2626">
        <div class="num" style="color:#dc2626">{critical}</div>
        <div class="lbl">Critical</div>
      </div>
      <div class="metric-box" style="border-top:3px solid #ea580c">
        <div class="num" style="color:#ea580c">{high}</div>
        <div class="lbl">High Risk</div>
      </div>
      <div class="metric-box" style="border-top:3px solid #ca8a04">
        <div class="num" style="color:#ca8a04">{medium}</div>
        <div class="lbl">Medium</div>
      </div>
      <div class="metric-box" style="border-top:3px solid #16a34a">
        <div class="num" style="color:#16a34a">{low}</div>
        <div class="lbl">Low</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    col_a, col_b = st.columns(2)

   
    with col_a:
        st.markdown('<div class="card-title">Risk Level Breakdown</div>', unsafe_allow_html=True)
        counts = [critical, high, medium, low]
        labels = ["Critical", "High", "Medium", "Low"]
        colors = ["#dc2626", "#ea580c", "#ca8a04", "#16a34a"]
        non_zero = [(l, c, col) for l, c, col in zip(labels, counts, colors) if c > 0]
        if non_zero:
            lbl, cnt, clr = zip(*non_zero)
            fig, ax = plt.subplots(figsize=(5, 4))
            fig.patch.set_facecolor("white")
            wedges, texts, autotexts = ax.pie(
                cnt, labels=lbl, colors=clr,
                autopct="%1.0f%%", startangle=140,
                pctdistance=0.75,
                wedgeprops={"edgecolor": "white", "linewidth": 2}
            )
            for at in autotexts:
                at.set_fontsize(9)
                at.set_color("white")
                at.set_fontweight("bold")
            for t in texts:
                t.set_fontsize(10)
            ax.set_title(f"Domain: {domain}", fontsize=11, pad=12, color="#334155")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

    
    with col_b:
        st.markdown('<div class="card-title">Clauses by Risk Level</div>', unsafe_allow_html=True)
        risk_order = ["critical", "high", "medium", "low"]
        risk_counts = df["risk_level"].value_counts().reindex(risk_order, fill_value=0)
        fig2, ax2 = plt.subplots(figsize=(5, 4))
        fig2.patch.set_facecolor("white")
        bars = ax2.barh(
            risk_counts.index[::-1],
            risk_counts.values[::-1],
            color=[RISK_COLOR[r] for r in risk_counts.index[::-1]],
            edgecolor="white", height=0.55
        )
        for bar in bars:
            w = bar.get_width()
            ax2.text(w + 0.2, bar.get_y() + bar.get_height() / 2,
                     str(int(w)), va="center", fontsize=10, color="#334155")
        ax2.set_xlabel("Number of clauses", fontsize=9, color="#64748b")
        ax2.spines[["top", "right", "left"]].set_visible(False)
        ax2.tick_params(axis="both", labelsize=10)
        ax2.set_facecolor("white")
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close()

    
    st.markdown("---")
    st.markdown('<div class="card-title">🔴 Top Priority Clauses (Critical &amp; High)</div>', unsafe_allow_html=True)
    top_df = df[df["risk_level"].isin(["critical", "high"])].head(5)
    if top_df.empty:
        st.info("No critical or high risk clauses found.")
    else:
        for _, row in top_df.iterrows():
            st.markdown(
                f'<div class="sent-card {row["risk_level"]}">'
                f'{row["sentence"]}&nbsp;&nbsp;'
                f'{badge_html(row["risk_level"])}&nbsp;{badge_html(row["importance"])}'
                f'</div>',
                unsafe_allow_html=True,
            )


with tab2:
    if not summary:
        st.warning("No summary available.")
    else:
      
        st.markdown(f"""
        <div style="background:{summary['verdict_color']}18;
                    border:1.5px solid {summary['verdict_color']}55;
                    border-radius:10px; padding:1rem 1.4rem; margin-bottom:1rem;">
          <div style="font-size:0.72rem;font-weight:600;letter-spacing:0.08em;
                      text-transform:uppercase;color:{summary['verdict_color']};margin-bottom:4px;">
            Overall Risk Verdict
          </div>
          <div style="font-size:1.4rem;font-weight:600;color:{summary['verdict_color']}">
            {summary['verdict']}
          </div>
          <div style="font-size:0.88rem;color:#334155;margin-top:4px">
            {summary['verdict_note']}
          </div>
        </div>
        """, unsafe_allow_html=True)

        col_s1, col_s2 = st.columns(2)

        # ── Key Obligations ──────────────────────────────
        with col_s1:
            st.markdown('<div class="card-title">📌 Key Obligations Found</div>', unsafe_allow_html=True)
            if summary["obligations"]:
                for s in summary["obligations"]:
                    row   = df[df["sentence"] == s]
                    risk  = row["risk_level"].values[0] if not row.empty else "medium"
                    st.markdown(
                        f'<div class="sent-card {risk}" style="font-size:0.83rem">'
                        f'{s}&nbsp;&nbsp;{badge_html(risk)}</div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.info("No explicit obligation clauses detected.")

        # ── Deadline Clauses ─────────────────────────────
        with col_s2:
            st.markdown('<div class="card-title">⏱️ Clauses with Timeframes / Deadlines</div>', unsafe_allow_html=True)
            if summary["deadlines"]:
                for s in summary["deadlines"]:
                    row  = df[df["sentence"] == s]
                    risk = row["risk_level"].values[0] if not row.empty else "medium"
                    st.markdown(
                        f'<div class="sent-card {risk}" style="font-size:0.83rem">'
                        f'{s}&nbsp;&nbsp;{badge_html(risk)}</div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.info("No specific timeframes detected.")

        st.markdown("---")

        # ── Critical clauses ─────────────────────────────
        if summary["top_critical"]:
            st.markdown('<div class="card-title">🔴 Critical Clauses — Must Action</div>', unsafe_allow_html=True)
            for s in summary["top_critical"]:
                st.markdown(
                    f'<div class="sent-card critical" style="font-size:0.85rem">{s}</div>',
                    unsafe_allow_html=True,
                )
            st.markdown("<br>", unsafe_allow_html=True)

        # ── High clauses ──────────────────────────────────
        if summary["top_high"]:
            st.markdown('<div class="card-title">🟠 High-Risk Clauses — Review Soon</div>', unsafe_allow_html=True)
            for s in summary["top_high"]:
                st.markdown(
                    f'<div class="sent-card high" style="font-size:0.85rem">{s}</div>',
                    unsafe_allow_html=True,
                )

        st.markdown("---")

        # ── Recommendations ───────────────────────────────
        st.markdown('<div class="card-title">✅ Recommendations for This Document</div>', unsafe_allow_html=True)
        for i, rec in enumerate(summary["recommendations"], 1):
            st.markdown(
                f"""<div style="display:flex;gap:0.8rem;align-items:flex-start;
                               margin:0.5rem 0;padding:0.7rem 1rem;
                               background:white;border:1px solid #e2e8f0;border-radius:8px;
                               font-size:0.88rem;color:#1e293b;line-height:1.6">
                      <span style="background:#0f172a;color:white;border-radius:50%;
                                   width:22px;height:22px;min-width:22px;font-size:0.72rem;
                                   display:flex;align-items:center;justify-content:center;
                                   font-weight:600">{i}</span>
                      <span>{rec}</span>
                    </div>""",
                unsafe_allow_html=True,
            )

with tab3:
    st.markdown('<div class="card-title">Ask a Question About This Document</div>', unsafe_allow_html=True)
    st.markdown(
        "<small style='color:#64748b'>Questions are answered by AI using only the content of this document — not general knowledge.</small>",
        unsafe_allow_html=True,
    )

   
    domain_suggestions = {
        "Banking"    : ["What must be reported within 30 days?",
                        "What are the AML training requirements?",
                        "What records must be retained and for how long?",
                        "What triggers a Suspicious Activity Report?"],
        "Healthcare" : ["What are the patient consent requirements?",
                        "What must be reported in case of a data breach?",
                        "How long must patient records be kept?",
                        "What are the prescribing obligations?"],
        "Insurance"  : ["How many days to settle a claim?",
                        "What are the policyholder cancellation rights?",
                        "What fraud obligations exist?",
                        "What must agents disclose before selling?"],
        "Technology" : ["What are the GDPR breach notification rules?",
                        "What user consent is required for cookies?",
                        "What data deletion rights do users have?",
                        "What are the AI system restrictions?"],
    }
    suggestions = domain_suggestions.get(
        domain,
        ["What are the main obligations?",
         "What are the reporting requirements?",
         "What deadlines are mentioned?",
         "What are the penalties for non-compliance?"],
    )

    st.markdown("**Try one of these:**")
    cols = st.columns(len(suggestions))
    chosen = None
    for col, q in zip(cols, suggestions):
        if col.button(q, use_container_width=True):
            chosen = q

    question = st.text_input(
        "Or type your own question",
        value=chosen if chosen else "",
        placeholder="e.g. What data must be encrypted?",
    )

    if question:
        with st.spinner("Finding relevant clauses and generating answer..."):
            result = answer_question(question, df, embedder, domain=domain)

        # ── AI Answer ─────────────────────────────────────
        st.markdown(
            f'<div class="qa-answer">{result["answer"]}</div>',
            unsafe_allow_html=True,
        )

        # ── Source Clauses used ───────────────────────────
        if result["sources"]:
            with st.expander(f"📎 {len(result['sources'])} source clause(s) used to generate this answer"):
                st.markdown(
                    "<small style='color:#64748b'>These are the clauses the AI read before answering your question.</small>",
                    unsafe_allow_html=True,
                )
                for s in result["sources"]:
                    row  = df[df["sentence"] == s]
                    risk = row["risk_level"].values[0] if not row.empty else "low"
                    st.markdown(
                        f'<div class="sent-card {risk}">{s}&nbsp;&nbsp;{badge_html(risk)}</div>',
                        unsafe_allow_html=True,
                    )

    # ── Q&A history in session ────────────────────────────
    if "qa_history" not in st.session_state:
        st.session_state.qa_history = []

    if question and "answer" in locals() and result["answer"]:
        # only add if it's a new question
        if not st.session_state.qa_history or st.session_state.qa_history[-1]["q"] != question:
            st.session_state.qa_history.append({"q": question, "a": result["answer"]})

    if len(st.session_state.qa_history) > 1:
        with st.expander("🕘 Previous questions this session"):
            for item in reversed(st.session_state.qa_history[:-1]):
                st.markdown(f"**Q:** {item['q']}")
                st.markdown(
                    f'<div class="qa-answer" style="font-size:0.83rem">{item["a"]}</div>',
                    unsafe_allow_html=True,
                )
                st.markdown("---")


with tab4:
    st.markdown('<div class="card-title">All Extracted Clauses</div>', unsafe_allow_html=True)

    col_f1, col_f2 = st.columns([1, 1])
    filter_risk = col_f1.multiselect(
        "Filter by risk level",
        options=["critical", "high", "medium", "low"],
        default=["critical", "high", "medium", "low"],
    )
    filter_imp = col_f2.multiselect(
        "Filter by importance",
        options=["critical", "high", "medium", "low"],
        default=["critical", "high", "medium", "low"],
    )

    filtered = df[
        df["risk_level"].isin(filter_risk) &
        df["importance"].isin(filter_imp)
    ]

    st.markdown(f"<small style='color:#64748b'>Showing {len(filtered)} of {len(df)} clauses</small>", unsafe_allow_html=True)

    for _, row in filtered.iterrows():
        st.markdown(
            f'<div class="sent-card {row["risk_level"]}">'
            f'{row["sentence"]}&nbsp;&nbsp;'
            f'Risk: {badge_html(row["risk_level"])}&nbsp;'
            f'Importance: {badge_html(row["importance"])}'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")
    csv = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️  Download results as CSV",
        data=csv,
        file_name="compliance_analysis.csv",
        mime="text/csv",
    )