import os, json, re, zipfile, tempfile, shutil
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

# Try FAISS (optional)
try:
    import faiss
except Exception:
    faiss = None

from sentence_transformers import SentenceTransformer

ROOT = os.path.dirname(__file__)
ZIP_PATH = os.path.join(ROOT, "qa_deployment.zip")
ART_DIR  = os.path.join(ROOT, "artifacts")
IDX_DIR  = os.path.join(ART_DIR, "qa_index")
MODEL_DIR= os.path.join(ART_DIR, "model")
STATIC_DIR = os.path.join(ROOT, "static")

AR_DIAC = re.compile(r"[\u0610-\u061A\u064B-\u065F\u06D6-\u06ED]")
MULTI_SPACE = re.compile(r"\s+")
def normalize_arabic(t: str) -> str:
    if not isinstance(t, str): return ""
    t = t.strip()
    t = AR_DIAC.sub("", t)
    t = t.replace("ـ","")
    t = (t.replace("أ","ا").replace("إ","ا").replace("آ","ا")
           .replace("ى","ي").replace("ة","ه").replace("ؤ","و").replace("ئ","ي"))
    t = MULTI_SPACE.sub(" ", t)
    return t.strip()

def ensure_artifacts():
    if os.path.isdir(ART_DIR) and os.path.isdir(IDX_DIR) and os.path.isdir(MODEL_DIR):
        return
    if not os.path.isfile(ZIP_PATH):
        raise FileNotFoundError("qa_deployment.zip not found next to app.py")
    tmpdir = tempfile.mkdtemp(prefix="qa_extract_")
    with zipfile.ZipFile(ZIP_PATH, "r") as z:
        z.extractall(tmpdir)
    # move contents to ART_DIR
    os.makedirs(ART_DIR, exist_ok=True)
    for name in os.listdir(tmpdir):
        src = os.path.join(tmpdir, name)
        dst = os.path.join(ART_DIR, name)
        if os.path.exists(dst):
            shutil.rmtree(dst) if os.path.isdir(dst) else os.remove(dst)
        shutil.move(src, dst)
    shutil.rmtree(tmpdir, ignore_errors=True)

ensure_artifacts()

# Load data/model/index
df = pd.read_parquet(os.path.join(IDX_DIR, "data.parquet"))
meta = json.load(open(os.path.join(IDX_DIR, "meta.json"), encoding="utf-8"))
model = SentenceTransformer(MODEL_DIR)

IS_E5 = bool(meta.get("is_e5", False))
QUERY_PREFIX   = meta.get("query_prefix", "query: " if IS_E5 else "")
PASSAGE_PREFIX = meta.get("passage_prefix", "passage: " if IS_E5 else "")

use_faiss = False
index = None
emb = None
faiss_path = os.path.join(IDX_DIR, "faiss.index")
emb_path   = os.path.join(IDX_DIR, "embeddings.npy")

if faiss is not None and os.path.exists(faiss_path):
    index = faiss.read_index(faiss_path)
    use_faiss = True
elif os.path.exists(emb_path):
    emb = np.load(emb_path)
else:
    passages = (PASSAGE_PREFIX + df["q_norm"]).tolist()
    emb = model.encode(passages, batch_size=128, normalize_embeddings=True).astype("float32")

def encode_query(text: str) -> np.ndarray:
    s = QUERY_PREFIX + normalize_arabic(text)
    v = model.encode([s], normalize_embeddings=True)[0].astype("float32")
    return v

def answer_best(q: str):
    v = encode_query(q)
    if use_faiss:
        D, I = index.search(v[None, :], 1)
        idx = int(I[0][0]); score = float(D[0][0])
    else:
        sims = emb @ v
        idx = int(np.argmax(sims)); score = float(sims[idx])
    row = df.iloc[idx]
    return {
        "answer": row["answer"],
        "matched_question": row["question"],
        "category": row["category"],
        "score": round(score, 4)
    }

app = FastAPI(title="Medical QA (Retriever)", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

@app.post("/api/answer")
async def api_answer(payload: dict):
    q = payload.get("query","").strip()
    if not q:
        return {"answer":"رجاء اكتب سؤالك.","matched_question":"","category":"","score":0.0}
    return answer_best(q)

@app.get("/api/health")
async def health():
    return {"ok": True}

# Serve the static front-end
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
