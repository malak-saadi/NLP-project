"""
╔══════════════════════════════════════════════════════════════════════╗
║          Medical Symptom Checker — Gradio Web Application           ║
║          NLP Mini Project | ESI Sidi Bel Abbès                      ║
║          Model: BERT (bert-base-uncased) + TF-IDF                   ║
╚══════════════════════════════════════════════════════════════════════╝

HOW TO RUN:
    pip install gradio transformers torch datasets nltk scikit-learn
    python app.py
"""

# ── Imports ───────────────────────────────────────────────────────────────────
import re, os, warnings
import numpy as np
import pandas as pd
import nltk
import torch
import gradio as gr
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoTokenizer, AutoModel
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

warnings.filterwarnings("ignore")

# ── NLTK downloads ────────────────────────────────────────────────────────────
nltk.download("stopwords", quiet=True)
nltk.download("wordnet",   quiet=True)
nltk.download("punkt",     quiet=True)

# ── Device ────────────────────────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[INFO] Using device: {DEVICE}")

# ─────────────────────────────────────────────────────────────────────────────
# 1. DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────
print("[INFO] Loading dataset...")
dataset = load_dataset("BI55/MedText")
df = dataset["train"].to_pandas()
df.columns = ["symptom", "diagnosis"]
print(f"[INFO] Dataset loaded — {len(df)} samples")

# ─────────────────────────────────────────────────────────────────────────────
# 2. PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────
STOP_WORDS = set(stopwords.words("english")) - {"not", "no", "pain", "severe", "chronic", "acute"}
lemmatizer = WordNetLemmatizer()

def preprocess(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s\-]", " ", text)
    tokens = [lemmatizer.lemmatize(t) for t in text.split()
              if t not in STOP_WORDS and len(t) > 1]
    return " ".join(tokens)

print("[INFO] Preprocessing texts...")
df["symptom_clean"] = df["symptom"].apply(preprocess)

# ─────────────────────────────────────────────────────────────────────────────
# 3. TF-IDF MODEL
# ─────────────────────────────────────────────────────────────────────────────
print("[INFO] Building TF-IDF index...")
tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2)
tfidf_matrix = tfidf.fit_transform(df["symptom_clean"])
print("[INFO] TF-IDF ready")

def predict_tfidf(query: str, top_k: int = 3):
    q_vec = tfidf.transform([preprocess(query)])
    sims  = cosine_similarity(q_vec, tfidf_matrix).flatten()
    top_idx = sims.argsort()[-top_k:][::-1]
    return [{"rank": i+1, "similarity": float(sims[idx]),
             "diagnosis": df["diagnosis"].iloc[idx]}
            for i, idx in enumerate(top_idx)]

# ─────────────────────────────────────────────────────────────────────────────
# 4. BERT MODEL
# ─────────────────────────────────────────────────────────────────────────────
print("[INFO] Loading BERT model...")
MODEL_NAME = "bert-base-uncased"
tokenizer  = AutoTokenizer.from_pretrained(MODEL_NAME)
bert_model = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE)
bert_model.eval()
print("[INFO] BERT loaded ✓")

def embed(texts, batch_size=32, max_length=128):
    """Mean-pooled BERT embeddings."""
    all_emb = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i: i + batch_size]
        enc = tokenizer(batch, padding=True, truncation=True,
                        max_length=max_length, return_tensors="pt")
        enc = {k: v.to(DEVICE) for k, v in enc.items()}
        with torch.no_grad():
            out = bert_model(**enc)
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (out.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        all_emb.append(pooled.cpu().numpy())
    return np.vstack(all_emb)

print("[INFO] Building BERT embedding index (this takes ~1 min)...")
bert_matrix = embed(df["symptom"].tolist())
print(f"[INFO] BERT index ready — shape {bert_matrix.shape}")

def predict_bert(query: str, top_k: int = 3):
    q_emb = embed([query])
    sims  = cosine_similarity(q_emb, bert_matrix).flatten()
    top_idx = sims.argsort()[-top_k:][::-1]
    return [{"rank": i+1, "similarity": float(sims[idx]),
             "diagnosis": df["diagnosis"].iloc[idx]}
            for i, idx in enumerate(top_idx)]

# ─────────────────────────────────────────────────────────────────────────────
# 5. GRADIO UI
# ─────────────────────────────────────────────────────────────────────────────

EXAMPLE_QUERIES = [
    "A 55-year-old male presents with severe chest pain radiating to the left arm, sweating, nausea and shortness of breath.",
    "A 7-year-old child has high fever for 3 days, red rash on the body, red eyes, and sore throat.",
    "A 30-year-old woman has persistent cough, night sweats, weight loss of 8 kg over 2 months, and fatigue.",
    "A 65-year-old diabetic male presents with severe lower back pain, frequent urination, and burning sensation.",
    "A newborn baby presents with eye redness and thick yellow discharge. The mother had untreated chlamydia.",
]

CSS = """
/* ── Global ── */
body { font-family: 'Georgia', serif !important; background: #0d1117 !important; }

/* Header area */
.app-header {
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
    border-radius: 16px;
    padding: 32px 40px;
    margin-bottom: 20px;
    border: 1px solid #2a3f5f;
    box-shadow: 0 8px 32px rgba(0,0,0,0.4);
}
.app-header h1 {
    font-size: 2rem;
    color: #e0f2fe;
    margin: 0 0 6px 0;
    letter-spacing: 0.5px;
}
.app-header p {
    color: #94a3b8;
    margin: 0;
    font-size: 0.95rem;
}

/* Cards */
.result-card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 20px 24px;
    margin-bottom: 14px;
    transition: border-color 0.2s;
}
.result-card:hover { border-color: #58a6ff; }

.rank-badge {
    display: inline-block;
    background: #1f6feb;
    color: #fff;
    border-radius: 6px;
    padding: 2px 10px;
    font-size: 0.8rem;
    font-weight: bold;
    margin-right: 10px;
}
.sim-badge {
    display: inline-block;
    background: #238636;
    color: #fff;
    border-radius: 6px;
    padding: 2px 10px;
    font-size: 0.8rem;
}

/* Buttons */
.gr-button-primary {
    background: linear-gradient(90deg, #1f6feb, #388bfd) !important;
    border: none !important;
    color: white !important;
    border-radius: 8px !important;
    font-weight: bold !important;
}
.gr-button-secondary {
    border: 1px solid #30363d !important;
    color: #8b949e !important;
    border-radius: 8px !important;
}

/* Disclaimer */
.disclaimer {
    background: #1c2128;
    border-left: 4px solid #d29922;
    border-radius: 6px;
    padding: 12px 16px;
    color: #8b949e;
    font-size: 0.85rem;
    margin-top: 8px;
}

footer { display: none !important; }
"""

def format_results(predictions: list) -> str:
    """Format predictions as clean HTML cards."""
    if not predictions:
        return "<p style='color:#8b949e'>No results found.</p>"

    html = ""
    for p in predictions:
        sim_pct  = round(p["similarity"] * 100, 1)
        diag_txt = p["diagnosis"].replace("\n", "<br>")
        color    = "#238636" if sim_pct >= 70 else "#d29922" if sim_pct >= 45 else "#f85149"
        html += f"""
        <div class="result-card">
          <div style="margin-bottom:10px">
            <span class="rank-badge">#{p['rank']}</span>
            <span class="sim-badge" style="background:{color}">
              Similarity: {sim_pct}%
            </span>
          </div>
          <div style="color:#c9d1d9; line-height:1.7; font-size:0.95rem">
            {diag_txt}
          </div>
        </div>"""
    return html


def run_checker(symptom_text: str, model_choice: str, top_k: int):
    """Main prediction handler."""
    symptom_text = symptom_text.strip()
    if len(symptom_text) < 20:
        return ("<div class='disclaimer'>⚠️ Please enter a more detailed "
                "symptom description (at least 20 characters).</div>")

    predict_fn = predict_bert if model_choice == "🧠 BERT (Recommended)" else predict_tfidf
    predictions = predict_fn(symptom_text, top_k=int(top_k))
    return format_results(predictions)


# ─── Build Interface ──────────────────────────────────────────────────────────
with gr.Blocks(css=CSS, title="Medical Symptom Checker") as demo:

    # Header
    gr.HTML("""
    <div class="app-header">
      <h1>🏥 Medical Symptom Checker</h1>
      <p>
        NLP Mini Project &nbsp;|&nbsp; ESI Sidi Bel Abbès &nbsp;|&nbsp;
        BERT + TF-IDF Retrieval System
      </p>
    </div>
    """)

    with gr.Row():
        # ── Left panel: Input ──────────────────────────────────────────────
        with gr.Column(scale=5):
            symptom_input = gr.Textbox(
                label="📋 Patient Symptom Description",
                placeholder=(
                    "Describe the patient's symptoms in detail...\n\n"
                    "Example: A 45-year-old male presents with severe chest pain "
                    "radiating to his left arm, sweating and shortness of breath."
                ),
                lines=7,
                max_lines=12,
            )

            with gr.Row():
                model_choice = gr.Radio(
                    choices=["🧠 BERT (Recommended)", "📄 TF-IDF (Fast)"],
                    value="🧠 BERT (Recommended)",
                    label="Model",
                )
                top_k = gr.Slider(
                    minimum=1, maximum=5, step=1, value=3,
                    label="Number of results",
                )

            with gr.Row():
                submit_btn = gr.Button("🔍 Analyze Symptoms", variant="primary", scale=3)
                clear_btn  = gr.Button("🗑️ Clear",            variant="secondary", scale=1)

            gr.HTML("<div class='disclaimer'>⚠️ <b>Disclaimer:</b> This tool is a "
                    "research prototype for educational purposes only. "
                    "It is NOT a substitute for professional medical advice.</div>")

        # ── Right panel: Output ────────────────────────────────────────────
        with gr.Column(scale=6):
            gr.Markdown("### 🩺 Diagnosis Predictions")
            result_html = gr.HTML(
                value="<p style='color:#8b949e; padding:20px'>Results will appear here...</p>"
            )

    # ── Examples ──────────────────────────────────────────────────────────────
    gr.Markdown("### 💡 Example Queries — click to try")
    gr.Examples(
        examples=[[q, "🧠 BERT (Recommended)", 3] for q in EXAMPLE_QUERIES],
        inputs=[symptom_input, model_choice, top_k],
        outputs=result_html,
        fn=run_checker,
        cache_examples=False,
        label="",
    )

    # ── Stats row ─────────────────────────────────────────────────────────────
    gr.HTML(f"""
    <div style="display:flex; gap:16px; margin-top:16px; flex-wrap:wrap">
      <div style="background:#161b22; border:1px solid #30363d; border-radius:10px;
                  padding:14px 22px; flex:1; min-width:140px; text-align:center">
        <div style="font-size:1.6rem; font-weight:bold; color:#58a6ff">{len(df):,}</div>
        <div style="color:#8b949e; font-size:0.85rem">Training Samples</div>
      </div>
      <div style="background:#161b22; border:1px solid #30363d; border-radius:10px;
                  padding:14px 22px; flex:1; min-width:140px; text-align:center">
        <div style="font-size:1.6rem; font-weight:bold; color:#3fb950">bert-base-uncased</div>
        <div style="color:#8b949e; font-size:0.85rem">BERT Model</div>
      </div>
      <div style="background:#161b22; border:1px solid #30363d; border-radius:10px;
                  padding:14px 22px; flex:1; min-width:140px; text-align:center">
        <div style="font-size:1.6rem; font-weight:bold; color:#d29922">{DEVICE.upper()}</div>
        <div style="color:#8b949e; font-size:0.85rem">Running on</div>
      </div>
      <div style="background:#161b22; border:1px solid #30363d; border-radius:10px;
                  padding:14px 22px; flex:1; min-width:140px; text-align:center">
        <div style="font-size:1.6rem; font-weight:bold; color:#f78166">BI55/MedText</div>
        <div style="color:#8b949e; font-size:0.85rem">Dataset</div>
      </div>
    </div>
    """)

    # ── Event handlers ────────────────────────────────────────────────────────
    submit_btn.click(
        fn=run_checker,
        inputs=[symptom_input, model_choice, top_k],
        outputs=result_html,
    )
    clear_btn.click(
        fn=lambda: ("", "<p style='color:#8b949e; padding:20px'>Results will appear here...</p>"),
        outputs=[symptom_input, result_html],
    )
    symptom_input.submit(
        fn=run_checker,
        inputs=[symptom_input, model_choice, top_k],
        outputs=result_html,
    )

# ─────────────────────────────────────────────────────────────────────────────
# 6. LAUNCH
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "="*60)
    print("  🚀 Launching Medical Symptom Checker")
    print("  📡 Open your browser at: http://localhost:7860")
    print("="*60 + "\n")
    demo.launch(
        server_name="0.0.0.0",   # accessible on local network
        server_port=7860,
        share=False,              # set True to get a public gradio.live link
        inbrowser=True,           # auto-open browser
    )
