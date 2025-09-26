#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json, re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import faiss
from transformers import CLIPModel, CLIPProcessor

# ==========================
#  Yollar / Sabitler
# ==========================
BASE_DIR       = Path(__file__).resolve().parent
DATA_DIR       = BASE_DIR / "data" / "prepared"
CATALOG_JSONL  = BASE_DIR / "ayakkabilar.jsonl"
EMB_NPZ        = DATA_DIR / "img_embeds.npz"
FAISS_INDEX    = DATA_DIR / "flo_index.faiss"
CKPT_HEAD      = BASE_DIR / "checkpoints" / "clip_head_epoch5.pt"

# Yerel görsellerin kök klasörü (senin klasör yapın)
IMAGES_ROOT    = (BASE_DIR / "ayakkabi_resimleri").resolve()
VALID_EXTS     = {".jpg", ".jpeg", ".png", ".webp"}

# İstersen burayı yerel klasör yapabilirsin: "./models/clip-b32"
MODEL_ID = "openai/clip-vit-base-patch32"
device   = "cpu"  # istersen "cuda" veya "mps"

# ==========================
#  Yardımcılar (normalize)
# ==========================
COLOR_MAP = {
  "beyaz":"white","siyah":"black","kahverengi":"brown","bej":"beige",
  "mavi":"blue","kırmızı":"red","kirmizi":"red","yeşil":"green","gri":"grey",
  "pembe":"pink","mor":"purple","lacivert":"blue","kum":"beige","ekru":"beige"
}

def _norm_color(c: str) -> str:
    if not c: return ""
    k = str(c).strip().lower()
    return COLOR_MAP.get(k, k)

def _price_to_float(p) -> float:
    if p is None: return 0.0
    s = re.sub(r"[^\d,\.]", "", str(p))
    if s.count(",")==1 and s.count(".")>=1:
        s = s.replace(".","").replace(",",".")
    elif s.count(",")==1 and s.count(".")==0:
        s = s.replace(",",".")
    try: return float(s)
    except: return 0.0

def _exists(p: str) -> bool:
    try:
        return bool(p) and Path(p).expanduser().resolve().exists()
    except Exception:
        return False

def _pick_rep_from_dir(pid: str) -> str:
    """ayakkabi_resimleri/<pid> klasörünü tarayıp en iyi resmi döndürür."""
    d = IMAGES_ROOT / str(pid)
    if not d.is_dir():
        return ""
    imgs = [p for p in d.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTS]
    if not imgs:
        return ""
    imgs.sort(key=lambda x: x.name.lower())
    # “-1-”, “_f1”, “front”, “_a1” önceliği
    for p in imgs:
        s = p.name.lower()
        if "-1-" in s or "_f1" in s or "front" in s or "_a1" in s:
            return str(p)
    return str(imgs[0])

# ==========================
#  JSONL → DataFrame
# ==========================
def read_jsonl_to_df(path: Path) -> pd.DataFrame:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            obj = json.loads(line)

            # normalize alanlar
            obj["color_norm"] = _norm_color(obj.get("color"))
            obj["price_try"]  = _price_to_float(obj.get("price"))

            # garanti edilen kolonlar
            for k in [
                "product_id","brand","name","url","category",
                "gender","outer_material","inner_material","ankle_height",
                "rep_image_path","angle1_path",
                "image_paths"  # ; ile ayrılmış olabilir
            ]:
                obj.setdefault(k, None)
            rows.append(obj)

    df = pd.DataFrame(rows)
    if "product_id" in df.columns:
        df["product_id"] = df["product_id"].astype(str)
    return df

def uniq(series: pd.Series):
    return sorted([x for x in series.dropna().unique().tolist() if str(x).strip()])

# ==========================
#  Model / Head
# ==========================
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
    # CLIP'i safetensors ile yükle (önce offline, yoksa online)
    def _load_clip(model_id: str, device: str):
        try:
            model = CLIPModel.from_pretrained(
                model_id,
                use_safetensors=True,
                local_files_only=True
            ).to(device).eval()
            proc = CLIPProcessor.from_pretrained(
                model_id,
                local_files_only=True
            )
        except Exception:
            model = CLIPModel.from_pretrained(
                model_id,
                use_safetensors=True,
                local_files_only=False
            ).to(device).eval()
            proc = CLIPProcessor.from_pretrained(
                model_id,
                local_files_only=False
            )
        return model, proc

    model, proc = _load_clip(MODEL_ID, device)

    head = ImageProjHead(512).to(device).eval()
    if CKPT_HEAD.exists():
        sd = torch.load(CKPT_HEAD, map_location=device)
        sd = sd.get("state_dict", sd)
        head.load_state_dict(sd, strict=False)
    return model, proc, head

@st.cache_resource
def load_data():
    # 1) JSONL → DF
    if not CATALOG_JSONL.exists():
        st.error(f"JSONL bulunamadı: {CATALOG_JSONL}")
        st.stop()
    df = read_jsonl_to_df(CATALOG_JSONL)

    # 2) Embedding/Index yükle
    if EMB_NPZ.exists():
        arr = np.load(EMB_NPZ, allow_pickle=True)
        Z = arr["Z"].astype("float32")             # (N,512)
        ROW_IDX = arr["ROW_IDX"].astype("int32")   # df index eşleşmesi
        META = list(arr["META"])                   # meta listesi (dict)
    else:
        st.error("NPZ bulunamadı. Önce `python build_index_clip.py --rep-policy angles --write-faiss` çalıştırın.")
        st.stop()

    if FAISS_INDEX.exists():
        index = faiss.read_index(str(FAISS_INDEX))
    else:
        index = faiss.IndexFlatIP(Z.shape[1]); index.add(Z)

    # 3) product_id benzersiz olsun (duplicate’leri temizle)
    df = df[df["product_id"].str.len() > 0]
    df = df.drop_duplicates(subset=["product_id"], keep="first")

    # 4) benzersiz sözlük
    meta_map_by_pid = df.set_index("product_id").to_dict(orient="index")

    return df, Z, ROW_IDX, META, index, meta_map_by_pid

@torch.no_grad()
def embed_image(pil_img, model, proc, head):
    inputs = proc(images=[pil_img], return_tensors="pt").to(device)
    f = model.get_image_features(**inputs)  # (1,512)
    f = F.normalize(f, dim=-1)
    f = head(f)
    v = f[0].detach().cpu().numpy().astype("float32")
    return v

# ==========================
#  Meta benzerliği (isteğe bağlı)
# ==========================
def meta_similarity(q_brand, q_cat, q_color,
                    m_brand, m_cat, m_color):
    def norm(x): return (x or "").strip().lower()
    qb, qc, qcl = norm(q_brand), norm(q_cat), norm(q_color)
    mb, mc, mcl = norm(m_brand), norm(m_cat), norm(m_color)
    score = 0.0
    if qb:  score += 0.5 if qb == mb else (0.25 if qb and qb in mb else 0.0)
    if qc:  score += 0.3 if qc == mc else (0.15 if qc and qc in mc else 0.0)
    if qcl: score += 0.2 if qcl == mcl else (0.1 if qcl and qcl in mcl else 0.0)
    return float(min(1.0, score))

# ==========================
#  Sonuçları göster
# ==========================
def show_results(df, row_idxs, scores, meta_scores, enrich_map):
    cols = st.columns(min(5, max(1, len(row_idxs))))
    for i, (ridx, sc, msc) in enumerate(zip(row_idxs, scores, meta_scores)):
        row = df.iloc[int(ridx)]
        pid = str(row.get("product_id",""))
        extra = enrich_map.get(pid, {})

        # --- GÖRSEL SEÇİM (lokal dosya öncelikli) ---
        chosen_img = ""
        cand1 = row.get("rep_image_path") or row.get("angle1_path") or ""
        if _exists(cand1):
            chosen_img = str(Path(cand1).expanduser().resolve())

        if not chosen_img:
            paths_str = (row.get("image_paths") or extra.get("image_paths") or "").strip()
            if paths_str:
                for p in paths_str.split(";"):
                    p = p.strip()
                    if _exists(p):
                        chosen_img = str(Path(p).expanduser().resolve())
                        break

        if not chosen_img:
            chosen_img = _pick_rep_from_dir(pid)

        # --- Meta alanları ---
        brand   = extra.get("brand",   row.get("brand",""))
        color   = extra.get("color_norm", row.get("color",""))
        gender  = extra.get("gender", "")
        outer_m = extra.get("outer_material","")
        inner_m = extra.get("inner_material","")
        ankle   = extra.get("ankle_height","")
        price   = extra.get("price_try", row.get("price_try", 0.0))
        url     = extra.get("url", row.get("url",""))

        with cols[i % len(cols)]:
            if chosen_img:
                st.image(chosen_img, use_container_width=True)
            else:
                st.write("(Resim bulunamadı)")

            st.markdown(f"**{brand}** · {color} · *{row.get('category','') or extra.get('category','')}*")
            st.caption(
                f"PID: {pid} · Görüntü skoru: {sc:.3f} · Meta skoru: {msc:.2f}\n\n"
                f"**Gender:** {gender or '-'} | **Outer:** {outer_m or '-'} | **Inner:** {inner_m or '-'} | "
                f"**Ankle:** {ankle or '-'} | **₺:** {price:.0f}"
            )
            if isinstance(url, str) and url.startswith("http"):
                st.write(f"[Ürün sayfası]({url})")

# ==========================
#  UI
# ==========================
st.set_page_config(page_title="FLOSnap - Görüntü + Meta Harman", layout="wide")
st.title("👟 FLOSnap · Görsel Katalog + Görüntü/Meta Harman (CPU)")

model, proc, head = load_backbone_and_head()
df, Z, ROW_IDX, META, index, meta_map_by_pid = load_data()

with st.sidebar:
    st.header("Arama Ayarları")
    k = st.slider("Kaç sonuç (K)?", 1, 30, 12)
    alpha = st.slider("Görüntü ağırlığı α", 0.0, 1.0, 0.7, 0.05)
    st.caption("Skor = α·cosine(img,img_db) + (1-α)·MetaSkor")
    st.divider()
    st.subheader("İsteğe Bağlı Filtre/İpucu (free text)")
    q_brand = st.text_input("Marka (örn. adidas, nike)")
    q_cat   = st.text_input("Kategori (örn. sneaker, bot)")
    q_color = st.text_input("Renk (örn. beyaz, siyah)")
    st.caption(f"IMG ROOT: {IMAGES_ROOT}")
    st.caption(f"Exists: {IMAGES_ROOT.exists()}")

uploaded = st.file_uploader("Bir ürün görseli yükle (JPG/PNG/WebP)", type=["jpg","jpeg","png","webp"])

if uploaded is not None:
    try:
        qimg = Image.open(uploaded).convert("RGB")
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
        pid = str(m.get("product_id") or df.iloc[ridx].get("product_id",""))
        m_brand = m.get("brand") or meta_map_by_pid.get(pid, {}).get("brand")
        m_cat   = m.get("category") or meta_map_by_pid.get(pid, {}).get("category")
        m_color = (m.get("color_norm") or m.get("color") or
                   meta_map_by_pid.get(pid, {}).get("color_norm") or
                   meta_map_by_pid.get(pid, {}).get("color"))
        msc = meta_similarity(q_brand, q_cat, q_color, m_brand, m_cat, m_color)
        s = float(alpha*sim + (1.0-alpha)*msc)
        fused.append((ridx, s, sim, msc))

    fused.sort(key=lambda x: x[1], reverse=True)
    fused = fused[:k]

    st.subheader("En benzer ürünler (harmanlanmış)")
    show_results(
        df,
        [r for r,_,_,_ in fused],
        [sim for _,_,sim,_ in fused],
        [msc for *_, msc in fused],
        enrich_map=meta_map_by_pid
    )
else:
    st.info("Başlamak için bir görsel yükle.")
