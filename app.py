#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import streamlit as st
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
import faiss
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor
import pandas as pd


# ---- Yollar ----
DATA_DIR    = Path("data/prepared")
CATALOG_CSV = Path("catalog_overview.csv")
EMB_NPZ     = DATA_DIR / "img_embeds.npz"
FAISS_INDEX = DATA_DIR / "flo_index.faiss"
CKPT_HEAD   = Path("checkpoints/clip_head_epoch4.pt")

MODEL_ID = "openai/clip-vit-base-patch32"
device = "cpu"  # CPU

# ---- Fine-tuned projection head ----
class ImageProjHead(nn.Module):
    def __init__(self, dim=512, hid=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim,hid), nn.ReLU(inplace=True), nn.Linear(hid,dim)
        )
    def forward(self, x):
        x = self.net(x)
        return F.normalize(x, dim=-1)

@st.cache_resource
def load_backbone_and_head():
    model = CLIPModel.from_pretrained(MODEL_ID).to(device).eval()
    proc  = CLIPProcessor.from_pretrained(MODEL_ID)
    head = ImageProjHead(512).to(device).eval()
    if CKPT_HEAD.exists():
        sd = torch.load(CKPT_HEAD, map_location=device)["state_dict"]
        head.load_state_dict(sd)
    return model, proc, head

@st.cache_resource
def load_data():
    df = pd.read_csv(CATALOG_CSV)

    if EMB_NPZ.exists():
        arr = np.load(EMB_NPZ, allow_pickle=True)
        Z = arr["Z"].astype("float32")             # (N,512)
        ROW_IDX = arr["ROW_IDX"].astype("int32")   # df index eşleşmesi
        META = list(arr["META"])                   # meta listesi
    else:
        st.error("NPZ bulunamadı. Önce `python build_index_clip.py --rep-policy angles --write-faiss` çalıştırın.")
        st.stop()

    if FAISS_INDEX.exists():
        index = faiss.read_index(str(FAISS_INDEX))
    else:
        index = faiss.IndexFlatIP(Z.shape[1]); index.add(Z)

    return df, Z, ROW_IDX, META, index

@torch.no_grad()
def embed_image(pil_img, model, proc, head):
    inputs = proc(images=[pil_img], return_tensors="pt").to(device)
    f = model.get_image_features(**inputs)  # (1,512)
    f = F.normalize(f, dim=-1)
    f = head(f)
    v = f[0].detach().cpu().numpy().astype("float32")
    return v

def meta_similarity(q_brand, q_cat, q_color, m_brand, m_cat, m_color):
    """Sezgisel 0..1 skor (tam/partial eşleşme)."""
    def norm(x): return (x or "").strip().lower()
    qb, qc, qcl = norm(q_brand), norm(q_cat), norm(q_color)
    mb, mc, mcl = norm(m_brand), norm(m_cat), norm(m_color)
    score = 0.0
    if qb:  score += 0.5 if qb == mb else (0.25 if qb and qb in mb else 0.0)
    if qc:  score += 0.3 if qc == mc else (0.15 if qc and qc in mc else 0.0)
    if qcl: score += 0.2 if qcl == mcl else (0.1 if qcl and qcl in mcl else 0.0)
    return float(min(1.0, score))

def show_results(df, row_idxs, scores, meta_scores):
    cols = st.columns(min(5, len(row_idxs)))
    for i, (ridx, sc, msc) in enumerate(zip(row_idxs, scores, meta_scores)):
        row = df.iloc[int(ridx)]
        with cols[i % len(cols)]:
            img_path = str(row.get("rep_image_path", row.get("angle1_path", "")))
            if isinstance(img_path, str) and Path(img_path).exists():
                st.image(img_path, use_container_width=True)
            else:
                st.write("(Resim bulunamadı)")
            st.markdown(f"**{row.get('brand','')}** · {row.get('color','')} · *{row.get('category','')}*")
            st.caption(f"PID: {row.get('product_id','')} · Görüntü skoru: {sc:.3f} · Meta skoru: {msc:.2f}")
            if isinstance(row.get("url"), str) and row["url"].startswith("http"):
                st.write(f"[Ürün sayfası]({row['url']})")

st.set_page_config(page_title="FLOSnap - Görüntü + Meta Harman", layout="wide")
st.title("👟 FLOSnap · 4-Görsel Katalog + Görüntü/Meta Harman (CPU)")

model, proc, head = load_backbone_and_head()
df, Z, ROW_IDX, META, index = load_data()

with st.sidebar:
    st.header("Arama Ayarları")
    k = st.slider("Kaç sonuç (K)?", 1, 30, 12)
    alpha = st.slider("Görüntü ağırlığı α", 0.0, 1.0, 0.7, 0.05)
    st.caption("Skor = α·cosine(img,img_db) + (1-α)·MetaSkor")
    st.divider()
    st.subheader("İsteğe Bağlı Filtre/İpucu")
    q_brand = st.text_input("Marka (ör. adidas, nike)")
    q_cat   = st.text_input("Kategori (ör. sneaker, bot)")
    q_color = st.text_input("Renk (ör. beyaz, siyah)")

uploaded = st.file_uploader("Bir ürün görseli yükle (jpg/png/webp)", type=["jpg","jpeg","png","webp"])

if uploaded is not None:
    try:
        qimg = Image.open(uploaded).convert("RGB")  # tamamı kullanılacak
    except:
        st.error("Görsel açılamadı."); st.stop()

    st.image(qimg, caption="Sorgu Görseli (tam resim)", width=360)

    # 1) Görüntü embedding + FAISS ilk arama
    q = embed_image(qimg, model, proc, head)
    D, I = index.search(q.reshape(1,-1), max(k*4, k))  # geniş çek, sonra harmanla

    # 2) Meta skoru + harman
    fused = []
    for nz_idx, sim in zip(I[0], D[0]):
        ridx = int(ROW_IDX[nz_idx])  # df iloc
        m = META[nz_idx].item() if hasattr(META[nz_idx], "item") else META[nz_idx]
        msc = meta_similarity(q_brand, q_cat, q_color, m.get("brand"), m.get("category"), m.get("color"))
        s = float(alpha*sim + (1.0-alpha)*msc)
        fused.append((ridx, s, sim, msc))

    fused.sort(key=lambda x: x[1], reverse=True)
    fused = fused[:k]

    st.subheader("En benzer ürünler (harmanlanmış)")
    show_results(df, [r for r,_,_,_ in fused], [sim for _,_,sim,_ in fused], [msc for *_, msc in fused])
else:
    st.info("Başlamak için bir görsel yükle.")
