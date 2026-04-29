# 🏥 Medical Symptom Checker — NLP Mini Project

> **ESI Sidi Bel Abbès** | Dr R. BOUSMAHA | NLP Mini Project

---

## 📦 Installation

```bash
pip install gradio transformers torch datasets nltk scikit-learn
```

## 🚀 Run the App

```bash
python app.py
```

Then open your browser at: **http://localhost:7860**

---

## 🌐 Share with your classmates (presentation day)

Change this line in `app.py`:

```python
demo.launch(share=False, ...)
# → change to:
demo.launch(share=True, ...)
```

Gradio will give you a **public link** like:
`https://xxxxxxxx.gradio.live`

---

## 🔧 Features

| Feature | Description |
|---|---|
| 🧠 BERT Model | `bert-base-uncased` with mean pooling + cosine similarity |
| 📄 TF-IDF Model | Baseline model for comparison |
| 🔢 Top-K Results | Choose 1 to 5 diagnosis results |
| 💡 Examples | Pre-loaded example queries to demo |
| 📊 Stats Panel | Shows dataset size, model, device |

---

## 📁 Project Structure

```
project/
├── app.py                    ← Gradio web application
├── SymptomChecker_Complete.ipynb  ← Full NLP notebook
└── README.md
```

---

## ⚠️ Disclaimer

This tool is a **research prototype** for educational purposes only.  
It is **NOT** a substitute for professional medical advice.
