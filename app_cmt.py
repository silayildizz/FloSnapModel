#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FloSnap – Multimodal Arama (Metin + Görsel) — TÜM FEAUTURE'LARLA SIRALAMA
- Görsel + metin benzerliği ayrı hesaplanır, w_img ile birleştirilir
- Meta/öznitelik (brand/category/color/material/ankle/gender) puanı ayrı hesaplanır
- Final: final = alpha_img * (w_img*sim_img + (1-w_img)*sim_txt) + (1-alpha_img)*meta
- Ayakkabı olmayan görsellere karşı zero-shot kontrol (CLIP) eklenmiştir.
- **Önemli (bu sürüm):** FAISS id → PID → df eşlemesi, alt klasörlerde görsel çözümleme,
  embedding bozukluğu koruması, debug çıktıları.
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
HAS_FAISS = True
try:
    import faiss  # type: ignore
except Exception:
    HAS_FAISS = False

# ---- Torch / Transformers ----
import torch
from transformers import CLIPModel, CLIPProcessor

# ----------------------------
# Konfig
# ----------------------------
MODEL_ID          = "openai/clip-vit-base-patch32"
DATA_DIR          = Path("data/prepared")
EMB_NPZ           = DATA_DIR / "img_embeds.npz"
FAISS_INDEX_PATH  = DATA_DIR / "flo_index.faiss"   # opsiyonel
CATALOG_JSONL     = Path("ayakkabilar.jsonl")
IMAGES_ROOT       = Path("ayakkabi_resimleri")

RESULT_COUNT      = 12
DEFAULT_ALPHA_IMG = 0.85   # final'de benzerlik vs meta
DEFAULT_W_IMG     = 0.90   # görsel vs metin

USE_FAISS_FILE    = True
USE_LLM_DEFAULT   = False  # placeholder

# ---- Ayakkabı kontrolü (CLIP zero-shot) ----
SHOE_PROMPTS = [
    "a photo of a shoe",
    "a photo of a sneaker",
    "a photo of a boot",
    "not a shoe",
]

def is_shoe(pil_img: Image.Image, model, proc, device, threshold: float = 0.30) -> Tuple[bool, Dict[str, float]]:
    """
    CLIP zero-shot kontrolü: Görseli 'shoe/sneaker/boot' vs 'not a shoe' ile karşılaştırır.
    threshold: 'ayakkabı olasılığı' bunun altındaysa 'ayakkabı değil' say.
    """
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
    details = {"p_shoe": shoe_prob, "p_not_shoe": not_shoe_prob}
    return (shoe_prob >= threshold), details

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
    """
    PID klasörü varsa önce oradan; yoksa IMAGES_ROOT içinde rglob ile arar.
    URL listesi varsa ilkini döner.
    """
    pid = str(row.get("product_id","")).strip()
    if pid and IMAGES_ROOT.exists():
        sub = IMAGES_ROOT / pid
        if sub.exists():
            for p in sub.glob(f"{pid}*.*"):
                return str(p)
        for p in IMAGES_ROOT.rglob(f"{pid}*.*"):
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
    model = CLIPModel.from_pretrained(MODEL_ID).to(device)
    proc  = CLIPProcessor.from_pretrained(MODEL_ID)
    return model, proc, device

# ----------------------------
# Embedding & Index (P dahil)
# ----------------------------
@st.cache_resource
def load_embeddings_and_index() -> Dict[str, Any]:
    if not EMB_NPZ.exists():
        raise FileNotFoundError(f"Embedding dosyası bulunamadı: {EMB_NPZ}")

    arr = np.load(str(EMB_NPZ), allow_pickle=True)
    Z = arr["Z"].astype("float32")
    P = arr["P"].astype(str) if "P" in arr.files else None

    # Güvenlik: bozuk Z'yi yakala
    norms = np.linalg.norm(Z, axis=1) if len(Z) else np.array([])
    if len(norms) and float(np.median(norms)) < 1e-6:
        raise RuntimeError("Embedding dosyası bozuk görünüyor (norm≈0). Lütfen Z/P'yi yeniden üretin.")

    Z = l2_normalize(Z, axis=1)

    index = None
    if HAS_FAISS:
        try:
            if USE_FAISS_FILE and FAISS_INDEX_PATH.exists():
                index = faiss.read_index(str(FAISS_INDEX_PATH))
                if index.ntotal != Z.shape[0]:
                    index = None  # dosya ile Z uyuşmuyor, RAM'de kur
            if index is None:
                index = faiss.IndexFlatIP(Z.shape[1]); index.add(Z)
        except Exception:
            index = None

    return {"Z": Z, "P": P, "index": index, "ntotal": Z.shape[0]}

@st.cache_resource
def load_catalog() -> pd.DataFrame:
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
    return df.reset_index(drop=True)

# ----------------------------
# Encode
# ----------------------------
def encode_image_vec(pil_img: Image.Image, device, model, proc) -> np.ndarray:
    pil_img = pil_img.convert("RGB")
    inputs = proc(images=[pil_img], return_tensors="pt").to(device)
    with torch.no_grad():
        feats = model.get_image_features(**inputs)
        feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats.detach().cpu().numpy().astype("float32")

def encode_text_vec(text: str, device, model, proc) -> np.ndarray:
    toks = proc(text=[text], padding=True, return_tensors="pt").to(device)
    with torch.no_grad():
        feats = model.get_text_features(**toks)
        feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats.detach().cpu().numpy().astype("float32")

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
# UI
# ----------------------------
st.set_page_config(page_title="👟 FloSnap – Tüm Feature'larla Sıralama", page_icon="👟", layout="wide")
st.title("👟 FloSnap – İlk Görsel + Tüm Feature'lara Göre Sıralama")

with st.sidebar:
    st.subheader("Ayarlar")
    alpha_img = st.slider("Final skorunda benzerlik (sim) ağırlığı (α)", 0.50, 1.00, DEFAULT_ALPHA_IMG, 0.05)
    w_img     = st.slider("Görsel benzerlik ağırlığı (w_img)", 0.50, 1.00, DEFAULT_W_IMG, 0.05,
                          help="sim = w_img·sim_img + (1-w_img)·sim_txt")
    k_results = st.slider("Gösterilecek sonuç sayısı (K)", 4, 40, RESULT_COUNT, 1)
    preview_w = st.slider("Sorgu görseli genişliği (px)", 160, 640, 300, 10)
    shoe_thresh = st.slider("Ayakkabı eşiği (p_shoe)", 0.10, 0.90, 0.30, 0.05,
                            help="p_shoe < eşik ise aramayı durdur ve uyarı göster")
    st.markdown("---")
    st.caption("LLM niyet çıkarımı (kapalı). Heuristics devrede.")
    USE_LLM = st.checkbox("LLM niyet (placeholder)", value=USE_LLM_DEFAULT)

# Load
try:
    model, proc, device = load_clip()
    pack = load_embeddings_and_index()
    Zspace, P, index, ntotal = pack["Z"], pack.get("P"), pack["index"], pack["ntotal"]
    df = load_catalog()
except Exception as e:
    st.error(f"Yükleme hatası: {e}")
    st.stop()

st.success(f"İndeks: {ntotal} vektör • FAISS: {'ON' if index is not None else 'OFF'} • Katalog: {len(df)} ürün")
st.caption(f"debug: Zdim={Zspace.shape[1]} • has_P={P is not None}")

# PID → df index sözlüğü (P varsa)
pid_to_dfidx = (
    {str(pid): i for i, pid in enumerate(df["product_id"].astype(str))}
    if (P is not None and "product_id" in df.columns) else None
)

# Query panel
colL, colR = st.columns([1,1])
with colL:
    uploaded = st.file_uploader("🔼 Aradığın ayakkabının görselini yükle", type=["jpg","jpeg","png","webp"])
with colR:
    text_query = st.text_input("📝 (Opsiyonel) Metin ekle", "")
    brand_hint   = st.text_input("Marka ipucu", "")
    category_hint= st.text_input("Kategori ipucu", "")
    color_hint   = st.text_input("Renk ipucu", "")
    free_hint    = st.text_input("Serbest ipucu", "")

run = st.button("Ara")

# Search
if run:
    # --- Sorgu görselini göster + AYAKKABI KONTROLÜ ---
    if uploaded is not None:
        try:
            _pil_preview = Image.open(io.BytesIO(uploaded.read()))
            st.markdown("### 👟 Sorgu Görseli")
            st.image(_pil_preview, clamp=True, width=preview_w)

            ok, det = is_shoe(_pil_preview, model, proc, device, threshold=shoe_thresh)
            st.caption(f"p_shoe≈{det['p_shoe']:.2f} • p_not_shoe≈{det['p_not_shoe']:.2f}")
            if not ok:
                st.error("⚠️ Bu görsel ayakkabı gibi görünmüyor. Lütfen ayakkabı fotoğrafı yükleyin.")
                st.stop()

            img_bytes = io.BytesIO()
            _pil_preview.save(img_bytes, format="PNG")
            img_bytes = img_bytes.getvalue()
        except Exception as e:
            st.warning(f"Görsel okunamadı: {e}")
            uploaded = None
            img_bytes = None
    else:
        img_bytes = None
        st.info("Görsel yüklenmedi. Yalnızca metinden arama yapılır.")

    # --- Embedding'leri üret ---
    image_vec = None
    if img_bytes is not None:
        pil = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        image_vec = encode_image_vec(pil, device, model, proc)

    text_vec = None
    if text_query.strip():
        text_vec = encode_text_vec(text_query.strip(), device, model, proc)

    if image_vec is None and text_vec is None:
        st.error("Lütfen bir görsel yükleyin veya metin yazın.")
        st.stop()

    # --- Aday havuzu (embedding id'leri) ---
    TOPM = min(k_results * 10, ntotal)

    def do_search(vec):
        if vec is None: return None, None
        if index is not None:
            D, I = index.search(vec, k=TOPM); return D[0], I[0]
        else:
            return numpy_search(vec, Zspace, topk=TOPM)

    cand_ids_set = set()
    s_img_top, ids_img_top = do_search(image_vec)
    s_txt_top, ids_txt_top = do_search(text_vec)
    if s_img_top is not None: cand_ids_set.update(ids_img_top.tolist())
    if s_txt_top is not None: cand_ids_set.update(ids_txt_top.tolist())

    if not cand_ids_set:
        st.info("Aday bulunamadı.")
        st.stop()

    cand_ids = np.array(sorted(cand_ids_set), dtype=int)  # embedding id'leri

    # --- FAISS id → PID → df index eşleme ---
    if P is not None and pid_to_dfidx is not None:
        emb_ids_list, df_ids_list = [], []
        for eid in cand_ids.tolist():
            if 0 <= eid < len(P):
                pid = P[eid]
                did = pid_to_dfidx.get(pid, -1)
                if did >= 0:
                    emb_ids_list.append(eid)
                    df_ids_list.append(did)
        emb_ids = np.array(emb_ids_list, dtype=int)
        df_ids  = np.array(df_ids_list, dtype=int)
    else:
        emb_ids = cand_ids
        df_ids  = cand_ids

    if emb_ids.size == 0:
        st.info("Aday bulunamadı (mapping sonrası).")
        st.stop()

    # --- Benzerlikler (cosine) ---
    def sims_against(vec):
        if vec is None or emb_ids.size == 0: 
            return np.zeros(len(emb_ids), dtype=np.float32)
        return (vec @ Zspace[emb_ids].T)[0]

    sim_img = sims_against(image_vec)
    sim_txt = sims_against(text_vec)
    if (image_vec is not None) and (text_vec is not None):
        sim_comb = DEFAULT_W_IMG * sim_img + (1.0 - DEFAULT_W_IMG) * sim_txt if w_img is None else (w_img * sim_img + (1.0 - w_img) * sim_txt)
    elif image_vec is not None:
        sim_comb = sim_img
    else:
        sim_comb = sim_txt

    st.caption(
        f"debug: cand={len(emb_ids)} • max(sim_img)={(sim_img.max() if sim_img.size else 0):.3f} • "
        f"max(sim_txt)={(sim_txt.max() if sim_txt.size else 0):.3f}"
    )

    # --- Intent & hints ---
    intent = heuristic_intent(text_query) if text_query.strip() else {
        "occasion":"any","style":[],"material":[],"color_pref":[],"gender":"any","ankle":[]
    }
    hints  = {"brand": brand_hint, "category": category_hint, "color": color_hint, "free": free_hint}

    # --- Meta skor + final ---
    rows_out = []
    for did, s_img, s_txt, s_c in zip(df_ids.tolist(), sim_img.tolist(), sim_txt.tolist(), sim_comb.tolist()):
        if 0 <= did < len(df):
            r = df.iloc[int(did)].to_dict()
            meta_total, comp = meta_score_with_breakdown(r, hints, intent)
            final = float(alpha_img * s_c + (1.0 - alpha_img) * meta_total)
            rows_out.append((final, s_img, s_txt, s_c, meta_total, comp, r))

    rows_out.sort(key=lambda x: x[0], reverse=True)
    selected = rows_out[:k_results]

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
                    st.caption(f"sim_img: {s_img:.3f}\nsim_txt: {s_txt:.3f}\nsim_comb: {s_c:.3f}\nmeta: {meta_total:.3f}")
                    comp_items = [f"{k}:{v:.2f}" for k,v in comp.items() if v>0]
                    if comp_items:
                        st.caption("meta breakdown → " + ", ".join(comp_items))
                st.divider()
