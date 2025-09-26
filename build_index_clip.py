#!/usr/bin/env python3
# -*- embeddingleri alır ve faiss i burda yaparız indeksleme -*-

import argparse, json, re
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor

# FAISS (opsiyonel ama tavsiye)
try:
    import faiss
    HAVE_FAISS = True
except Exception:
    HAVE_FAISS = False


# ---------- Fine-tuned projection head ----------
class ImageProjHead(nn.Module):
    def __init__(self, dim=512, hid=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hid), nn.ReLU(inplace=True), nn.Linear(hid, dim)
        )
    def forward(self, x):
        x = self.net(x)
        return F.normalize(x, dim=-1)


# ---------- Argümanlar ----------
def load_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", default="ayakkabilar.jsonl",
                    help="JSONL veya CSV: ürün kataloğu")
    ap.add_argument("--out", default="data/prepared")
    ap.add_argument("--model", default="openai/clip-vit-base-patch32")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--rep-policy", choices=["rep","avg","angles"], default="angles",
                    help="rep: rep_image_path; avg: image_paths ort.; angles: angle1..4 ort., yoksa fallback")
    ap.add_argument("--head", default="checkpoints/clip_head_epoch4.pt",
                    help="fine-tuned head path (yoksa base CLIP kullanılır)")
    ap.add_argument("--write-faiss", action="store_true",
                    help="FAISS index dosyası yaz (IndexFlatIP)")
    return ap.parse_args()


# ---------- Yardımcılar (normalize) ----------
COLOR_MAP = {
  "beyaz":"white","siyah":"black","kahverengi":"brown","bej":"beige",
  "mavi":"blue","kırmızı":"red","kirmizi":"red","yeşil":"green","gri":"grey",
  "pembe":"pink","mor":"purple","lacivert":"blue","kum":"beige","ekru":"beige"
}

def _norm_color(c: str) -> str:
    if c is None: return ""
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


# ---------- Katalog yükleyici (CSV veya JSONL) ----------
def read_catalog_df(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"Katalog bulunamadı: {path}")

    if path.suffix.lower() == ".jsonl":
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
                for k in ["product_id","brand","name","url","category",
                          "gender","outer_material","inner_material","ankle_height",
                          "rep_image_path","angle1_path","angle2_path","angle3_path","angle4_path",
                          "image_paths"]:
                    obj.setdefault(k, None)
                rows.append(obj)
        df = pd.DataFrame(rows)
    else:
        # CSV
        df = pd.read_csv(path)
        if "color_norm" not in df.columns and "color" in df.columns:
            df["color_norm"] = df["color"].apply(_norm_color)
        if "price_try" not in df.columns and "price" in df.columns:
            df["price_try"] = df["price"].apply(_price_to_float)

        # eksik olabilecek kolonları tamamla
        for k in ["name","gender","outer_material","inner_material","ankle_height",
                  "rep_image_path","angle1_path","angle2_path","angle3_path","angle4_path",
                  "image_paths","category","url","product_id"]:
            if k not in df.columns: df[k] = None

    # product_id string olsun
    if "product_id" in df.columns:
        df["product_id"] = df["product_id"].astype(str)

    return df


# ---------- Model yükle ----------
def load_model(model_id, head_path, device="cpu"):
    clip = CLIPModel.from_pretrained(
    model_id,
    use_safetensors=True,      # << ÖNEMLİ
    local_files_only=False     # cache varsa True da yapabilirsin
).to(device).eval()

    proc = CLIPProcessor.from_pretrained(model_id)
    head = ImageProjHead(512).to(device).eval()
    if head_path and Path(head_path).exists():
        sd_all = torch.load(head_path, map_location=device)
        sd = sd_all.get("state_dict", sd_all)
        head.load_state_dict(sd, strict=False)
    return clip, proc, head


# ---------- Görüntüyü açar pil ile----------
def pil_open_rgb(p):
    try:
        return Image.open(p).convert("RGB")
    except Exception:
        return None  # bozukları atla

def _exists(p):
    return isinstance(p, str) and p.strip() and Path(p).exists()

def parse_paths_from_row(row, policy: str):
    """policy'ye göre görsel yolu listesi döndür."""
    if policy == "angles":
        cols = ["angle1_path","angle2_path","angle3_path","angle4_path"]
        if all(c in row.index for c in cols):
            paths = [str(row[c]) for c in cols if _exists(row[c])]
            if paths:
                return paths
        # fallback
        policy = "avg" if isinstance(row.get("image_paths", None), str) else "rep"

    if policy == "avg":
        s = str(row.get("image_paths","") or "").strip()
        if s:
            cand = [p.strip() for p in s.split(";") if _exists(p)]
            if cand:
                return cand
        policy = "rep"

    if policy == "rep":
        rp = str(row.get("rep_image_path","") or "").strip()
        return [rp] if _exists(rp) else []

    return []


# ---------- Embedding ----------
@torch.no_grad()
def embed_images(clip, proc, head, imgs, device="cpu"):
    if not imgs:
        return None
    imgs = [im for im in imgs if im is not None]
    if not imgs:
        return None
    inputs = proc(images=imgs, return_tensors="pt", padding=True).to(device)
    f = clip.get_image_features(**inputs)   # (M,512)
    f = F.normalize(f, dim=-1)
    f = head(f)                             # fine-tuned head (varsa)
    return f.cpu().numpy().astype("float32")


# ---------- Ana akış ----------
def main():
    args = load_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    device = "cpu"  # istersen "cuda" yap

    clip, proc, head = load_model(args.model, args.head, device)
    df = read_catalog_df(Path(args.catalog))

    if "product_id" not in df.columns:
        raise SystemExit("Katalogta 'product_id' kolonu yok.")

    Z_list, META_list, RIDX_list = [], [], []

    for i, row in tqdm(df.iterrows(), total=len(df), desc="Embedding"):
        paths = parse_paths_from_row(row, args.rep_policy)
        imgs = [pil_open_rgb(p) for p in paths]
        e = embed_images(clip, proc, head, imgs, device)  # (M,512) veya None
        if e is None:
            vec = np.zeros((512,), dtype="float32")
        else:
            vec = e.mean(axis=0) if e.ndim == 2 else e
            nrm = np.linalg.norm(vec) + 1e-9
            vec = (vec / nrm).astype("float32")
        Z_list.append(vec)

        # META: app.py zengin gösterebilsin diye geniş tuttuk
        META_list.append({
            "product_id":      str(row.get("product_id","")),
            "brand":           str(row.get("brand","")),
            "name":            str(row.get("name","")),
            "url":             str(row.get("url","")),
            "category":        str(row.get("category","")),
            "price_try":       float(row.get("price_try", 0.0)),
            "color":           str(row.get("color","")),
            "color_norm":      str(row.get("color_norm","")),
            "gender":          str(row.get("gender","")),
            "outer_material":  str(row.get("outer_material","")),
            "inner_material":  str(row.get("inner_material","")),
            "ankle_height":    str(row.get("ankle_height","")),
            "rep_image_path":  str(row.get("angle1_path", row.get("rep_image_path","")))
        })
        RIDX_list.append(i)

    Z = np.vstack(Z_list).astype("float32")          # (N,512)
    META = np.array(META_list, dtype=object)
    ROW_IDX = np.array(RIDX_list, dtype=np.int32)

    # NPZ kaydet (app.py buna bakıyor)
    out_npz = out/"img_embeds.npz"
    np.savez_compressed(out_npz, Z=Z, META=META, ROW_IDX=ROW_IDX)
    df.to_parquet(out/"dataset.parquet", index=False)
    print("OK ->", out_npz.as_posix(), Z.shape)

    # FAISS yaz
    if args.write_faiss:
        if HAVE_FAISS:
            vecs = Z.astype("float32").copy()
            faiss.normalize_L2(vecs)                 # ✨ kritik
            index = faiss.IndexFlatIP(vecs.shape[1])
            index.add(vecs)
            faiss.write_index(index, str(out/"flo_index.faiss"))
            print("FAISS ->", (out/"flo_index.faiss").as_posix())
        else:
            print("Uyarı: faiss-cpu kurulu değil; indeks yazılmadı.")


if __name__ == "__main__":
    main()
