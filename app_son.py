#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FloSnap – Multimodal Arama (Metin + Görsel) — TÜM FEATURE'LARLA SIRALAMA (FINAL)
- Görsel + (metin veya ipuçlarından türetilen metin) birlikte kullanılır (füzyon).
- Metin boş olsa bile marka/kategori/renk/serbest ipuçlarından pseudo-text üretir.
- Final: final = alpha_img * (w_img*sim_img + (1-w_img)*sim_txt) + (1-alpha_img)*meta
- Ayakkabı olmayan görseller için CLIP zero-shot kontrolü vardır.
- DÜZELTMELER:
  * FAISS = IndexFlatIP (cosine) + unit-norm Z
  * TOPM ve gösterim sayısı k_results ile tutarlı
  * P→catalog mapping desteği (npz içindeki P varsa, doğru ürüne map’lenir)
"""

import os, io, json, re
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List

import numpy as np
import pandas as pd
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

import streamlit as st

# ---- FAISS opsiyonel ----
HAS_FAISS = False
try:
    import faiss  # type: ignore
except Exception:
    HAS_FAISS = False

# ---- Torch / Transformers ----
import torch
# --- Teşhis: hangi python ve paket sürümleri?
import sys
print("PY:", sys.executable)
try:
    import transformers as _tf
    print("Transformers ver:", _tf.__version__)
    print("Transformers file:", _tf.__file__)
except Exception as _e:
    print("Transformers import HATA:", _e)

# --- Güvenli CLIP import (üst modül + alt modül fallback)
try:
    from transformers import CLIPModel, CLIPProcessor
except Exception:
    from transformers.models.clip import CLIPModel, CLIPProcessor


# ----------------------------
# Konfig
# ----------------------------
MODEL_ID          = "openai/clip-vit-base-patch32"
DATA_DIR          = Path("data/prepared")
EMB_NPZ           = DATA_DIR / "img_embeds.npz"
FAISS_INDEX_PATH  = DATA_DIR / "flo_index.faiss"   # varsa kullanılır, yoksa in-memory kurulur
CATALOG_JSONL     = Path("ayakkabilar.jsonl")
IMAGES_ROOT       = Path("ayakkabi_resimleri")

RESULT_COUNT      = 12
DEFAULT_ALPHA_IMG = 0.85   # final'de benzerlik vs meta
DEFAULT_W_IMG     = 0.90   # görsel vs metin

USE_FAISS_FILE    = True   # FAISS dosyası varsa oku (ntotal!=N ise yeniden yaz)
USE_LLM_DEFAULT   = False  # placeholder (şimdilik heuristics)
# ---- Ayakkabı kontrolü (CLIP zero-shot) ----
SHOE_PROMPTS = [
    "a photo of a shoe",
    "a photo of a sneaker",
    "a photo of a boot",
    "not a shoe",
]
def is_shoe(pil_img: Image.Image, model, proc, device, threshold: float = 0.30) -> Tuple[bool, Dict[str, float]]:
    """CLIP zero-shot: shoe sınıfları vs 'not a shoe'."""
    model.eval()
    with torch.no_grad():
        text_inputs = proc(text=SHOE_PROMPTS, padding=True, return_tensors="pt")
        img_inputs  = proc(images=[pil_img.convert("RGB")], return_tensors="pt")
        img_inputs = {k: v.to(device) for k, v in img_inputs.items()}
        text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
        out = model(**{**img_inputs, **text_inputs})
        probs = out.logits_per_image.softmax(dim=-1)[0].detach().cpu().numpy()
    shoe_prob = float(probs[0] + probs[1] + probs[2])
    not_shoe_prob = float(probs[3])
    return (shoe_prob >= threshold), {"p_shoe": shoe_prob, "p_not_shoe": not_shoe_prob}
# ----------------------------
# Yardımcılar
# ----------------------------
def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(x, axis=axis, keepdims=True)
    n = np.maximum(n, eps)
    return x / n

def safe_lower(s: Any) -> str:
    try: return str(s).lower()
    except Exception: return ""

def read_jsonl(path: Path) -> List[dict]:
    out = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line=line.strip()
            if not line: continue
            try: out.append(json.loads(line))
            except Exception: pass
    return out

def resolve_rep_image(row: dict) -> Optional[str]:
    pid = str(row.get("product_id","")).strip()
    if pid and IMAGES_ROOT.exists():
        for p in IMAGES_ROOT.glob(f"{pid}*.*"):
            return str(p)
    urls = row.get("image_urls") or []
    if isinstance(urls, list) and urls:
        return urls[0]
    if isinstance(urls, str) and urls.strip().startswith("http"):
        return urls.strip()
    return None

# ----------------------------
# Materyal & bilek boyu
# ----------------------------
MATERIAL_SYNONYMS = {
    "deri": "deri", "hakiki deri": "deri",
    "rugan": "rugan", "patent": "rugan", "patent leather": "rugan",
    "suede": "süet", "süet": "süet", "nubuk":"nubuk",
    "mesh": "file", "file":"file", "tekstil":"tekstil", "kumaş":"tekstil",
    "sentetik":"sentetik","synthetic":"sentetik",
    "kauçuk":"kauçuk","rubber":"kauçuk", "eva":"eva", "pu":"pu","poliüretan":"pu",
    "gore-tex":"gore-tex","su geçirmez":"waterproof","waterproof":"waterproof"
}
MATERIAL_FIELDS = [
    "outer_material","upper_material","material",
    "inner_material","lining","insole","midsole","sole_material"
]
def extract_materials(row: dict, max_n: int = 4) -> List[str]:
    bag = " ".join(safe_lower(row.get(f,"")) for f in MATERIAL_FIELDS)
    bag += " " + safe_lower(row.get("name","")) + " " + safe_lower(row.get("category",""))
    found = []
    for k, norm in MATERIAL_SYNONYMS.items():
        if k in bag:
            found.append(norm)
    PRIORITY = ["waterproof","gore-tex","deri","rugan","süet","nubuk","tekstil","file","sentetik","kauçuk","eva","pu"]
    uniq = []
    for mat in PRIORITY:
        if mat in found: uniq.append(mat)
    for mat in found:
        if mat not in uniq: uniq.append(mat)
    return uniq[:max_n]

def infer_ankle_height(row: dict) -> str:
    text = " ".join([
        safe_lower(row.get("category","")),
        safe_lower(row.get("name","")),
        safe_lower(row.get("free_text","")),
        safe_lower(row.get("description","")),
    ])
    if any(k in text for k in ["high-top","high top","yüksek bilek","knee","over knee","calf"]):
        return "high"
    if any(k in text for k in ["mid-top","mid top","orta bilek","ankle boot","chelsea","chukka"]):
        return "mid"
    if "boot" in text or "bot" in text:
        return "high"
    if any(k in text for k in ["sneaker","koşu","running","tenis","basket","oxford","derby","loafer","babet","heel","stiletto","sandal"]):
        return "low"
    return "-"

def ankle_label_tr(level: str) -> str:
    return {"low":"Düşük", "mid":"Orta (Bilek)", "high":"Yüksek/Boot"}.get(level, "-")

# ----------------------------
# CLIP yükleme
# ----------------------------
@st.cache_resource
def load_clip():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(MODEL_ID).to(device).eval()
    proc  = CLIPProcessor.from_pretrained(MODEL_ID)
    return model, proc, device

# ----------------------------
# Embedding & Index
# ----------------------------
@st.cache_resource
def load_embeddings_and_index() -> Dict[str, Any]:
    if not EMB_NPZ.exists():
        raise FileNotFoundError(f"Embedding dosyası bulunamadı: {EMB_NPZ}")
    arr = np.load(str(EMB_NPZ), allow_pickle=True)
    if "Z" not in arr.files:
        raise ValueError("NPZ içinde 'Z' bulunamadı.")
    Z = arr["Z"].astype("float32")
    P = arr["P"] if "P" in arr.files else None  # mapping (örn. product_id listesi)
    Z = l2_normalize(Z, axis=1)

    index = None
    if HAS_FAISS:
        try:
            if USE_FAISS_FILE and FAISS_INDEX_PATH.exists():
                index = faiss.read_index(str(FAISS_INDEX_PATH))
                # Boyut ve ntotal uyuşmazsa IP + unit-norm ile yeniden yaz
                if getattr(index, "d", Z.shape[1]) != Z.shape[1] or getattr(index, "ntotal", -1) != Z.shape[0]:
                    index = faiss.IndexFlatIP(Z.shape[1]); index.add(Z)
                    try:
                        faiss.write_index(index, str(FAISS_INDEX_PATH))
                    except Exception:
                        pass
            if index is None:
                index = faiss.IndexFlatIP(Z.shape[1]); index.add(Z)
        except Exception:
            index = None  # numpy fallback
    return {"Z": Z, "P": P, "index": index, "ntotal": Z.shape[0]}

@st.cache_resource
def load_catalog() -> Tuple[pd.DataFrame, Dict[str,int]]:
    if not CATALOG_JSONL.exists():
        raise FileNotFoundError(f"Katalog dosyası bulunamadı: {CATALOG_JSONL}")
    rows = read_jsonl(CATALOG_JSONL)
    df = pd.DataFrame(rows)
    if "product_id" in df.columns:
        df = df.drop_duplicates("product_id", keep="first")
    # normalize urls
    def _norm_urls(x):
        if isinstance(x, list): return x
        if isinstance(x, str) and x.strip():
            parts = [u.strip() for u in re.split(r"[,\s]+", x) if u.strip().startswith("http")]
            return parts or []
        return []
    if "image_urls" in df.columns:
        df["image_urls"] = df["image_urls"].apply(_norm_urls)
    for c in ["brand","name","category","color","outer_material","inner_material","gender"]:
        if c in df.columns:
            df[c+"_lc"] = df[c].map(safe_lower)
    df["rep_image"] = df.apply(resolve_rep_image, axis=1)

    # product_id -> df index mapping
    pid2idx: Dict[str,int] = {}
    if "product_id" in df.columns:
        for i, pid in enumerate(df["product_id"].astype(str).tolist()):
            pid2idx[pid] = i

    return df.reset_index(drop=True), pid2idx

# ----------------------------
# Encode     temsil haline getiriyor metini veya görseli
# ----------------------------
def encode_image_vec(pil_img: Image.Image, device, model, proc) -> np.ndarray:
    pil_img = pil_img.convert("RGB")
    inputs = proc(images=[pil_img], return_tensors="pt").to(device)
    with torch.no_grad():
        feats = model.get_image_features(**inputs).float()
        feats = feats / feats.norm(dim=-1, keepdim=True)
    z = feats.detach().cpu().numpy().astype("float32")
    assert np.isfinite(z).all(), "Query image embedding NaN/Inf!"
    return z

def encode_text_vec(text: str, device, model, proc) -> np.ndarray:
    toks = proc(text=[text], padding=True, return_tensors="pt").to(device)
    with torch.no_grad():
        feats = model.get_text_features(**toks).float()
        feats = feats / feats.norm(dim=-1, keepdim=True)
    z = feats.detach().cpu().numpy().astype("float32")
    assert np.isfinite(z).all(), "Query text embedding NaN/Inf!"
    return z

# ----------------------------
# Intent & Meta (breakdown ile)
# ----------------------------
def heuristic_intent(text: str) -> dict:
    t = safe_lower(text)
    intent = {"occasion":"any","style":[],"material":[],"color_pref":[],"gender":"any","ankle":[]}
    if any(k in t for k in ["düğün","akşam yemeği","şık","takım elbise"]):
        intent["occasion"]="formal"; intent["style"]+=["dress_shoes","oxford","derby","heel"]; intent["material"]+=["deri"]
    if any(k in t for k in ["yağmur","waterproof","kar","kış"]):
        intent["occasion"]="outdoor"; intent["style"]+=["boot","waterproof"]
    if "high-top" in t or "yüksek bilek" in t: intent["ankle"].append("high")
    if "mid-top"  in t or "ankle boot"  in t or "chelsea" in t: intent["ankle"].append("mid")
    if "low-top"  in t or "düşük bilek" in t or "sneaker" in t: intent["ankle"].append("low")
    for k in ["style","material","color_pref","ankle"]:
        intent[k] = sorted(list(set(intent[k])))[:3]
    return intent

def meta_score_with_breakdown(row: dict, hints: Dict[str,str], intent: dict) -> Tuple[float, Dict[str,float]]:
    hay = " ".join([
        safe_lower(row.get("brand","")),
        safe_lower(row.get("name","")),
        safe_lower(row.get("category","")),
        safe_lower(row.get("color","")),
        safe_lower(row.get("outer_material","")),
        safe_lower(row.get("inner_material","")),
        safe_lower(row.get("gender","")),
    ])
    comp = {"style":0.0,"material":0.0,"color_hint":0.0,"brand_hint":0.0,"category_hint":0.0,"free_hint":0.0,"ankle":0.0,"gender":0.0}
    if any(s in hay for s in (s.lower() for s in intent.get("style",[]))): comp["style"] = 0.20
    if any(m in hay for m in (m.lower() for m in intent.get("material",[]))): comp["material"] = 0.12
    v = safe_lower(hints.get("brand",""));    comp["brand_hint"]    = 0.08 if v and v in hay else 0.0
    v = safe_lower(hints.get("category","")); comp["category_hint"] = 0.08 if v and v in hay else 0.0
    v = safe_lower(hints.get("color",""));    comp["color_hint"]    = 0.08 if v and v in hay else 0.0
    v = safe_lower(hints.get("free",""));     comp["free_hint"]     = 0.08 if v and v in hay else 0.0
    want_ankle = set(intent.get("ankle",[]))
    if want_ankle:
        got = infer_ankle_height(row)
        if got in want_ankle: comp["ankle"] = 0.10
    g = safe_lower(row.get("gender","")); qg = intent.get("gender","any")
    if qg != "any" and qg in g: comp["gender"] = 0.06
    total = float(max(0.0, min(1.0, sum(comp.values()))))
    return total, comp

# ----------------------------
# NumPy fallback
# ----------------------------
def numpy_search(query_vec: np.ndarray, Z: np.ndarray, topk: int):
    sims = (query_vec @ Z.T)[0]
    if topk >= sims.shape[0]:
        ids = np.argsort(-sims)
    else:
        part = np.argpartition(-sims, topk)[:topk]
        ids = part[np.argsort(-sims[part])]
    return sims[ids], ids

# ----------------------------
# Yardımcı: ipuçlarından pseudo-text
# ----------------------------
def compose_query_text(text_query: str, brand: str, category: str, color: str, free: str) -> str:
    """
    Metin boşsa bile ipuçlarını birleştirip CLIP için anlamlı bir prompt üretir.
    Türkçe + basit İngilizce eşlemelerle zenginleştirir.
    """
    parts = []
    t = (text_query or "").strip()
    if t:
        parts.append(t)

    # renk eşlemeleri (TR->EN basit)
    color_map = {
        "siyah":"black","kahverengi":"brown","beyaz":"white","bej":"beige","kırmızı":"red",
        "mavi":"blue","yeşil":"green","gri":"gray","lacivert":"navy","bordo":"burgundy"
    }
    color_tokens = []
    if color:
        color_lc = color.strip().lower()
        color_tokens.append(color_lc)
        if color_lc in color_map:
            color_tokens.append(color_map[color_lc])

    if brand:    parts.append(brand.strip())
    if category: parts.append(category.strip())
    if color_tokens: parts.extend(color_tokens)
    if free:     parts.append(free.strip())

    # ipuçları hiç yoksa boş dönebilir; çağıran kontrol eder
    return " ".join(p for p in parts if p)

# ----------------------------
# UI
# ----------------------------
st.set_page_config(page_title="👟 FloSnap Görsel Arama Motoru", page_icon="👟", layout="wide")
st.title("👟 FloSnap Görsel Arama Motoru")

with st.sidebar:
    st.subheader("Ayarlar")
    alpha_img = st.slider("Final skorunda benzerlik (α)", 0.50, 1.00, DEFAULT_ALPHA_IMG, 0.05)
    w_img     = st.slider("Görsel benzerlik ağırlığı (w_img)", 0.50, 1.00, DEFAULT_W_IMG, 0.05,
                          help="füzyon: q = normalize(w_img·img + (1-w_img)·txt)")
    k_results = st.slider("Gösterilecek sonuç sayısı (K)", 4, 40, RESULT_COUNT, 1)
    preview_w = st.slider("Sorgu görseli genişliği (px)", 160, 640, 300, 10)
    shoe_thresh = st.slider("Ayakkabı eşiği (p_shoe)", 0.10, 0.90, 0.30, 0.05,
                            help="p_shoe < eşik ise ayakkabı değil say")
    st.markdown("---")
    st.caption("LLM niyet çıkarımı (kapalı). Heuristics devrede.")

# Load
try:
    model, proc, device = load_clip()
    pack = load_embeddings_and_index()
    Zspace, P, index, ntotal = pack["Z"], pack["P"], pack["index"], pack["ntotal"]
    df, pid2idx = load_catalog()
except Exception as e:
    st.error(f"Yükleme hatası: {e}")
    st.stop()

st.success(f"İndeks: {ntotal} vektör • FAISS: {'ON' if index is not None else 'OFF'} • Katalog: {len(df)} ürün")

# Query panel
colL, colR = st.columns([1,1])
with colL:
    uploaded = st.file_uploader("🔼 Aradığın ayakkabının görselini yükle (opsiyonel)", type=["jpg","jpeg","png","webp"])
with colR:
    text_query   = st.text_input("📝 (Opsiyonel) Metin ekle", "")
    brand_hint   = st.text_input("Marka ipucu", "")
    category_hint= st.text_input("Kategori ipucu", "")
    color_hint   = st.text_input("Renk ipucu", "")
    free_hint    = st.text_input("Serbest ipucu", "")

run = st.button("Ara")

# Search
if run:
    # --- Sorgu görselini göster + ayakkabı kontrolü (varsa) ---
    img_bytes = None
    if uploaded is not None:
        try:
            _pil_preview = Image.open(uploaded).convert("RGB")
            st.markdown("### 👟 Sorgu Görseli")
            st.image(_pil_preview, clamp=True, width=preview_w)
            ok, det = is_shoe(_pil_preview, model, proc, device, threshold=shoe_thresh)
            st.caption(f"p_shoe≈{det['p_shoe']:.2f} • p_not_shoe≈{det['p_not_shoe']:.2f}")
            if not ok:
                st.error("⚠️ Bu görsel ayakkabı gibi görünmüyor. Lütfen ayakkabı fotoğrafı yükleyin.")
                st.stop()
            img_bytes = io.BytesIO(); _pil_preview.save(img_bytes, format="PNG"); img_bytes = img_bytes.getvalue()
        except Exception as e:
            st.warning(f"Görsel okunamadı: {e}")

    # --- Metin oluştur (metin boşsa ipuçlarından derle) ---
    composed_text = compose_query_text(text_query, brand_hint, category_hint, color_hint, free_hint)

    # Hiçbir sinyal yoksa (görsel yok & metin+hints yok) durdur
    if (img_bytes is None) and (not composed_text.strip()):
        st.error("Lütfen bir görsel yükleyin veya en az bir ipucu/metin girin.")
        st.stop()

    # --- Embedding'ler ---
    image_vec = None
    if img_bytes is not None:
        pil = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        image_vec = encode_image_vec(pil, device, model, proc)

    text_vec = None
    if composed_text.strip():
        text_vec = encode_text_vec(composed_text.strip(), device, model, proc)

    # --- Füzyon sorgu vektörü (BAĞIMLI arama) ---
    if (image_vec is not None) and (text_vec is not None):
        q = w_img * image_vec + (1.0 - w_img) * text_vec
        query_vec = q / np.linalg.norm(q, axis=1, keepdims=True)
    elif image_vec is not None:
        query_vec = image_vec
    else:
        query_vec = text_vec

    # === ADDED: Daha benzerleri öne çıkar (görsel-first recall + dinamik α) ===
        # === ADDED: Daha benzerleri öne çıkar (görsel-first recall + dinamik α) ===

    # 1) ADAY HAVUZU → varsa HER ZAMAN GÖRSEL vektörüyle çek (recall ↑)
    TOPM = min(int(ntotal), max(600, int(k_results) * 50))

    if index is not None:
        base_vec = image_vec if image_vec is not None else query_vec
        Dq, Iq = index.search(base_vec.astype("float32"), k=TOPM)
        cand_ids = Iq[0].tolist()
    else:
        base_vec = image_vec if image_vec is not None else query_vec
        _, cand_ids = numpy_search(base_vec.astype("float32"), Zspace, topk=TOPM)
        cand_ids = cand_ids.tolist()

    # 2) Benzerlikleri ayrı hesapla (görsel/metin) + füzyon skoru
    def sims_against(vec):
        if vec is None:
            return np.zeros(len(cand_ids), dtype=np.float32)
        return (vec @ Zspace[cand_ids].T)[0]

    sim_img = sims_against(image_vec)
    sim_txt = sims_against(text_vec)
    sim_comb = w_img * sim_img + (1.0 - w_img) * sim_txt  # füzyon skor

    # 3) Dinamik α: görsel benzerlik yüksekse α→1.0 (ilk 5–10 kalite ↑)
    p80 = float(np.percentile(sim_img, 80)) if len(sim_img) else 0.0
    p95 = float(np.percentile(sim_img, 95)) if len(sim_img) else 1.0

    def alpha_for_simg(s: float, a_low: float = alpha_img) -> float:
        if s >= p95: return 1.0
        if s <= p80: return a_low
        t = (s - p80) / max(1e-6, (p95 - p80))
        return a_low + t * (1.0 - a_low)

    # 4) Meta skor + FINAL (dinamik α ile)
    rows = []
    for idx_row, s_img, s_txt, s_c in zip(cand_ids, sim_img.tolist(), sim_txt.tolist(), sim_comb.tolist()):
        # P varsa embed satırı -> product_id -> df index
        if P is not None:
            pid = str(P[int(idx_row)])
            df_idx = pid2idx.get(pid)
        else:
            df_idx = int(idx_row) if 0 <= int(idx_row) < len(df) else None
        if df_idx is None:
            continue

        r = df.iloc[df_idx].to_dict()
        meta_total, comp = meta_score_with_breakdown(r, {"brand": brand_hint, "category": category_hint, "color": color_hint, "free": free_hint},
                                                     heuristic_intent(text_query.strip() if text_query.strip() else composed_text)
                                                     if (text_query.strip() or composed_text) else
                                                     {"occasion":"any","style":[],"material":[],"color_pref":[],"gender":"any","ankle":[]})

        a = alpha_for_simg(s_img)  # görseli güçlü olanı bozma
        final = float(a * s_c + (1.0 - a) * meta_total)

        rows.append((final, s_img, s_txt, s_c, meta_total, comp, r))

    # 5) Sırala ve K sonuç seç
    rows.sort(key=lambda x: x[0], reverse=True)
    selected = rows[:int(k_results)]
    # === /ADDED ===

 # --- Sonuçlar ---
    st.markdown("## 🔎 En Benzerler — Tüm Feature'lara Göre Sıralı")
    if not selected:
        st.info("Eşleşme bulunamadı.")
    else:
        for rank, (final, s_img, s_txt, s_c, meta_total, comp, r) in enumerate(selected, start=1):
            with st.container():
                c1, c2, c3 = st.columns([1,3,1])
                with c1:
                    rep = r.get("rep_image")
                    if isinstance(rep, str) and rep.startswith("http"):
                        st.image(rep)
                    elif isinstance(rep, str) and Path(rep).exists():
                        st.image(rep)
                with c2:
                    title = r.get("name") or "Ürün"
                    st.write(f"**{rank}. {title}**")
                    meta_txt = f"Marka: {r.get('brand','-')} · Renk: {r.get('color','-')} · Cinsiyet: {r.get('gender','-')}"
                    st.caption(meta_txt)
                    mats = extract_materials(r)
                    ank  = ankle_label_tr(infer_ankle_height(r))
                    st.caption(f"**Materyal**: {', '.join(mats) if mats else '-'} · **Bilek**: {ank}")
                    if r.get("url"):
                        st.link_button("Ürüne Git", r["url"], use_container_width=False)
                with c3:
                    st.metric("Final", f"{final:.3f}")
                    st.caption(f"sim_img: {s_img:.3f}\nsim_txt: {s_txt:.3f}\nsim_fusion: {s_c:.3f}\nmeta: {meta_total:.3f}")
                    comp_items = [f"{k}:{v:.2f}" for k,v in comp.items() if v>0]
                    if comp_items:
                        st.caption("meta breakdown → " + ", ".join(comp_items))
                st.divider()
