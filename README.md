# Medical QA Prototype

A simple **retrieval-based medical question answering system** for Arabic data — retrieval-only, with **no hallucinations**.

---

## 🚀 Project Overview
This project demonstrates how modern **multilingual embeddings** and **vector search** can be applied to build an efficient knowledge management tool for healthcare in Arabic.

---

## 📊 Dataset
- Collected **~120k Q&A pairs** from *Altibbi* using web scraping.  
- Covers **20 medical specialties**:  
  Dermatology, Oncology, General Medicine, Pediatrics, Respiratory Diseases, Gastroenterology, Hematology, Musculoskeletal & Rheumatology, Ophthalmology, Endocrinology, Cardiology, Urology, Internal Medicine, Gynecology, Psychiatry & Neurology, ENT (Ear, Nose, Throat), Plastic Surgery, General Surgery, Dentistry, Sexual Health.

---

## 🧹 Preprocessing
- Removed Arabic diacritics and elongation (tatweel).  
- Normalized letters (hamzas, yaa, taa marbouta).  
- Stripped URLs, emails, tags, and noisy characters.  
- Collapsed extra whitespace.  
- Output: `clean_train.parquet` (clean version of the dataset).

---

## 🔎 Embeddings & Retrieval
- **Embedding Model**: [E5 Multilingual Large](https://huggingface.co/intfloat/multilingual-e5-large).  
- Used **query:** and **passage:** prefixes for accurate representation.  
- **Vector Index**: [FAISS](https://github.com/facebookresearch/faiss) with cosine similarity.  
- Returns **Top-1 result**: closest answer, matched question, and similarity score.

---

## 🖥️ Application
- **Backend**: [FastAPI](https://fastapi.tiangolo.com/).  
- **Frontend**: Tailwind + Gradio (lightweight interface).  
- Workflow: user types a medical question → system retrieves the most relevant answer instantly.

---

## ⚠️ Disclaimer
This project is for **educational and knowledge management purposes only**.  
It is **not a medical diagnostic or treatment tool**.  

---

## 📌 How to Run Locally
```bash
# 1. Clone the repository
git clone https://github.com/USERNAME/medical-qa-site.git
cd medical-qa-site

# 2. Create virtual environment
python -m venv .venv
.\.venv\Scripts\activate  # (Windows)
# source .venv/bin/activate (macOS/Linux)

# 3. Install dependencies
pip install -r requirements.txt
pip install pyarrow   # required for parquet support

# 4. Start the server
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
