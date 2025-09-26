# app_pzt.py
# 👟 FloSnap – Görsel Arama (stabil, güvenli, FAISS + NumPy fallback)
# - Segfault azaltıcı thread ayarları
# - Pillow ile güvenli WEBP/JPEG açma
# - FAISS lazy import + NumPy cosine fallback
# - CLIP tabanlı görsel embedding
# - NPZ/CSV'den veri yükleme, cache'leme
# - UI: Sorgu görseli yükle, parametreler, sonuç listesi

# --------- Süreç düzeltmeleri (macOS segfault azaltır) ---------
import os
os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("MKL_NUM_THREADS","1")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
try:
    import torch
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
except Exception:
    pass

import faulthandler; faulthandler.enable()

# --------- Imports ---------
from io import BytesIO
from pathlib import Path
import json
import numpy as np
import pandas as pd
from PIL import Image, ImageFile, features
ImageFile.LOAD_TRUNCATED_IMAGES = True  # bozuk/eksik dosyalarda sert patlamayı engeller

import streamlit as st
from transformers import CLIPModel, CLIPProcessor

# --------- Yol/Sabitler ---------
BASE_DIR       = Path(__file__).parent
DATA_DIR       = BASE_DIR / "data" / "prepared"
EMB_NPZ_PATH   = DATA_DIR / "img_embeds.npz"        # içinde "Z" beklenir
FAISS_INDEX    = DATA_DIR / "flo_index.faiss"  
CATALOG_JSONL     = Path("ayakkabilar.jsonl")
CATALOG_CSV      = Path("catalog_overview.csv")  # meta için
MODEL_ID       = "openai/clip-vit-base-patch32"

# Opsiyonel: fine-tuned head checkpoint (PyTorch state_dict, 512->512 proje başı)
# Dosya yoksa otomatik atlanır.
CKPT_HEAD      = BASE_DIR / "checkpoints" / "clip_head_epoch5.pt"

# UI/Varsayılan parametreler
DEFAULT_ALPHA_Q       = 0.85   # final skorunda görsel benzerlik ağırlığı
DEFAULT_W_IMG         = 0.90   # görsel skor ağırlığı (meta ile miks yapılırsa)
DEFAULT_TOPK          = 12
DEFAULT_QUERY_IMG_WPX = 300
DEFAULT_P_SHOE        = 0.30   # (opsiyonel eşik; UI’da gösteriyoruz)

# --------- Utils ---------
def safe_open_image(file_like_or_path, convert_to="RGB") -> Image.Image:
    """
    Streamlit uploader'dan gelen dosya ya da dosya yolu alır,
    WEBP/JPEG fark etmeksizin güvenli açar.
    """
    try:
        if hasattr(file_like_or_path, "read"):
            data = file_like_or_path.read()
            # streamlit UploadedFile tekrar okunacaksa pointer'ı sıfırla
            try:
                file_like_or_path.seek(0)
            except Exception:
                pass
            im = Image.open(BytesIO(data))
        else:
            im = Image.open(file_like_or_path)
        # Pillow decode işlemini tamamlasın:
        im.load()
        if convert_to:
            im = im.convert(convert_to)
        return im
    except Exception as e:
        # Problemli WEBP/JPEG durumları için bir kez daha denemek istersen
        # burada alternatif yol yazılabilir.
        raise e

def l2_normalize(x, axis=-1, eps=1e-9):
    n = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / (n + eps)

# --------- Model ve Veri Cache ---------
@st.cache_resource(show_spinner=False)
def load_clip_model_and_processor(model_id: str):
    model = CLIPModel.from_pretrained(model_id)
    proc  = CLIPProcessor.from_pretrained(model_id)
    return model, proc

class ImageProjHeadTorch(torch.nn.Module):
    """512->512 basit MLP/Linear proj başı. CKPT varsa yüklenir, yoksa None döneriz."""
    def __init__(self, dim=512, hid=512):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(dim, hid),
            torch.nn.ReLU(inplace=True),
            torch.nn.Linear(hid, dim),
        )

    def forward(self, x):
        return self.net(x)

@st.cache_resource(show_spinner=False)
def load_optional_head(ckpt_path: Path):
    if ckpt_path.exists():
        head = ImageProjHeadTorch(dim=512, hid=512)
        sd = torch.load(str(ckpt_path), map_location="cpu")
        # state_dict direkt geldiyse:
        if isinstance(sd, dict) and all(k.startswith(('net.', '0.', '1.', '2.')) or k.endswith(('.weight','.bias')) for k in sd.keys()):
            head.load_state_dict(sd, strict=False)
        elif isinstance(sd, dict) and "state_dict" in sd:
            head.load_state_dict(sd["state_dict"], strict=False)
        else:
            # Farklı formatlarda olabilir; yükleyemezsek head'i kapatırız
            return None
        head.eval()
        return head
    return None

@st.cache_resource(show_spinner=False)
def load_embeddings_and_meta(npz_path: Path, csv_path: Path):
    assert npz_path.exists(), f"Embed dosyası yok: {npz_path}"
    arr = np.load(npz_path, allow_pickle=True)
    if "Z" not in arr:
        raise ValueError(f"{npz_path} içinde 'Z' anahtarı bulunamadı.")
    Z = arr["Z"].astype("float32")
    meta = None
    if csv_path.exists():
        meta = pd.read_csv(csv_path)
    return Z, meta

@st.cache_resource(show_spinner=False)
def load_faiss_index_if_exists(index_path: Path, dim: int):
    """
    Eğer FAISS index dosyası varsa ve import başarılıysa onu kullanır.
    Yoksa None döner (fallback NumPy cosine).
    """
    try:
        if index_path.exists():
            import faiss  # lazy import
            idx = faiss.read_index(str(index_path))
            # Boyut uyumu kontrolü (IndexFlatL2 gibi tiplerde d parametresi var)
            try:
                if getattr(idx, 'd', dim) != dim:
                    return None
            except Exception:
                pass
            return idx
    except Exception:
        return None
    return None

# --------- Embedding çıkarma ---------
def extract_image_embed(pil_img: Image.Image, model: CLIPModel, proc: CLIPProcessor, proj_head=None) -> np.ndarray:
    """
    PIL image -> CLIP image features (512)
    proj_head varsa 512->512 projeksiyon uygular.
    """
    with torch.no_grad():
        inputs = proc(images=pil_img, return_tensors="pt")
        image_features = model.get_image_features(**inputs)
        image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
        vec = image_features.cpu().numpy()[0]  # (512,)
        if proj_head is not None:
            # proj_head PyTorch, giriş numpy -> torch
            x = torch.from_numpy(vec).unsqueeze(0).float()
            y = proj_head(x).detach().cpu().numpy()[0]
            # yeniden normalize et
            y = y / (np.linalg.norm(y) + 1e-9)
            return y.astype("float32")
        return vec.astype("float32")

# --------- Arama (FAISS + NumPy fallback) ---------
def search_topk(query_vec: np.ndarray, Z: np.ndarray, k: int, faiss_index=None):
    """
    query_vec: (512,) float32
    Z: (N,512) float32
    faiss_index: varsa kullan
    return: (indices, distances_or_1_minus_sim)
    """
    if faiss_index is not None:
        try:
            import faiss  # lazy (sadece burada)
            q = query_vec.reshape(1, -1).astype("float32")
            D, I = faiss_index.search(q, k)
            return I[0], D[0]
        except Exception:
            pass  # FAISS patlarsa fallback'e düş
    # Fallback: cosine similarity (NumPy)
    q = query_vec
    q = q / (np.linalg.norm(q) + 1e-9)
    Zn = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)
    sims = Zn @ q  # (N,)
    idx = np.argsort(-sims)[:k]
    # FAISS'te D küçük daha iyi (L2). Cosine'da büyük daha iyi.
    # Arayüzle uyum için "mesafe" gibi göstermek istersek 1 - sim:
    return idx, 1 - sims[idx]

# --------- UI ---------
st.set_page_config(page_title="👟 FloSnap – Tüm Feature'lar", page_icon="👟", layout="wide")

with st.sidebar:
    st.header("Ayarlar")
    alpha_q  = st.slider("Final skorunda benzerlik (sim) ağırlığı (α)", 0.0, 1.0, DEFAULT_ALPHA_Q, 0.01, help="Genel skor mix'inde benzerlik ağırlığı")
    w_img    = st.slider("Görsel benzerlik ağırlığı (w_img)", 0.0, 1.0, DEFAULT_W_IMG, 0.01, help="Meta ile miks yapılırsa görsel skor ağırlığı")
    topk     = st.slider("Gösterilecek sonuç sayısı (K)", 1, 50, DEFAULT_TOPK, 1)
    q_img_w  = st.slider("Sorgu görseli genişliği (px)", 100, 800, DEFAULT_QUERY_IMG_WPX, 10)
    p_shoe   = st.slider("Ayakkabı eşiği (p_shoe)", 0.0, 1.0, DEFAULT_P_SHOE, 0.01, help="(opsiyonel/deneysel)")

st.title("🔎 Sorgu Görseli")

upl = st.file_uploader("Bir görsel yükle (JPG/PNG/WEBP)", type=["jpg","jpeg","png","webp"])
colL, colR = st.columns([1,2])

with colL:
    st.write("")

if upl is not None:
    try:
        q_img = safe_open_image(upl, convert_to="RGB")
        colL.image(q_img, caption="Sorgu görseli", width=q_img_w)
    except Exception as e:
        st.error("Görsel açılırken hata oluştu.")
        st.exception(e)
        st.stop()

# --------- Model/Veri yükleme (cache) ---------
with st.spinner("Model ve veri yükleniyor..."):
    model, processor = load_clip_model_and_processor(MODEL_ID)
    head = load_optional_head(CKPT_HEAD)
    Z, meta = load_embeddings_and_meta(EMB_NPZ_PATH, CATALOG_CSV)
    Z = Z.astype("float32")
    faiss_idx = load_faiss_index_if_exists(FAISS_INDEX, dim=Z.shape[1])

# --------- Arama Butonu ---------
do_search = st.button("Ara")

with colR:
    if do_search and upl is not None:
        try:
            # 1) Embed çıkar
            q_vec = extract_image_embed(q_img, model, processor, proj_head=head)  # (512,)
            # 2) Top-K
            idxs, dists = search_topk(q_vec, Z, topk, faiss_index=faiss_idx)

            # 3) Sonuçları göster
            st.subheader("🔁 Sonuçlar")
            if meta is not None and len(meta) == Z.shape[0]:
                # meta ile grid
                for i in idxs:
                    row = meta.iloc[int(i)] if i < len(meta) else None
                    with st.container(border=True):
                        left, right = st.columns([1,3])
                        if row is not None:
                            # Görsel kaynağı: image_path ya da url sütunu var mı?
                            img_src = None
                            for cand in ["image_path","image","img","image_url","image_urls","thumb","thumb_url"]:
                                if cand in row and pd.notna(row[cand]):
                                    img_src = row[cand]
                                    break
                            # image_urls JSON dizisi ise ilkini al
                            if isinstance(img_src, str) and img_src.strip().startswith('['):
                                try:
                                    l = json.loads(img_src)
                                    if isinstance(l, list) and l:
                                        img_src = l[0]
                                except Exception:
                                    pass
                            # göster
                            try:
                                if img_src and str(img_src).startswith(("http://","https://")):
                                    left.image(img_src, width=160)
                                elif img_src and Path(str(img_src)).exists():
                                    left.image(str(img_src), width=160)
                            except Exception:
                                pass

                            name  = row.get("name", "")
                            brand = row.get("brand", "")
                            color = row.get("color", "")
                            pid   = row.get("product_id","")
                            price = row.get("price","")
                            url   = row.get("url","")
                            sim_info = f"dist≈{float(dists[list(idxs).index(i)]):.4f}" if dists is not None else ""

                            right.markdown(f"**{name}**")
                            meta_line = " / ".join([x for x in [str(brand), str(color), f"PID:{pid}"] if x and x!='nan'])
                            right.write(meta_line)
                            if url and url != 'nan':
                                right.markdown(f"[Ürünü aç]({url})")
                            right.caption(sim_info)
                        else:
                            st.write(f"#{i}  (meta bulunamadı)")
            else:
                # Meta yoksa sadece indeksleri yaz
                st.write("Meta tablo bulunamadı; sadece indeksleri listeliyorum.")
                for rank, i in enumerate(idxs, 1):
                    st.write(f"{rank}. id={int(i)} dist≈{float(dists[rank-1]):.4f}")

        except Exception as e:
            st.error("Arama sırasında bir hata oluştu.")
            st.exception(e)
    elif upl is None:
        st.info("Lütfen bir sorgu görseli yükleyin ve **Ara**'ya basın.")
