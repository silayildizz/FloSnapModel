#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fine-tuned head ile embedding çıkarma (folders fallback).
- Kaynak: ayakkabilar.jsonl / catalog_enriched.jsonl / csv
- Görsel yolları yoksa: --images-root/<product_id> klasöründen temsilci görsel seçilir.
- Çıktı: data/prepared/img_embeds.npz (Z: (N,512), ROW_IDX, META), dataset.parquet
"""

import argparse, json
from pathlib import Path
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

MODEL_ID = "openai/clip-vit-base-patch32"
VALID_EXTS = {".jpg",".jpeg",".png",".webp"}

# ---------- Model ----------
class ImageProjHead(nn.Module):
    def __init__(self, dim=512, hid=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hid),
            nn.ReLU(inplace=True),
            nn.Linear(hid, dim),
        )
    def forward(self, x):
        x = self.net(x)
        return x / (x.norm(dim=-1, keepdim=True) + 1e-9)

# ---------- Helpers ----------
def load_img(p: str) -> Image.Image:
    try:
        return Image.open(p).convert("RGB")
    except Exception:
        return Image.new("RGB", (224, 224), (0, 0, 0))

def pick_from_dir(images_root: Path, pid: str):
    d = images_root / str(pid)
    if not d.is_dir():
        return []
    imgs = [p for p in d.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTS]
    if not imgs:
        return []
    imgs.sort(key=lambda x: x.name.lower())
    # önceliklendirme
    for p in imgs:
        s = p.name.lower()
        if "-1-" in s or "_f1" in s or "front" in s or "_a1" in s:
            return [str(p)]
    return [str(imgs[0])]

def row_paths(row, images_root: Path):
    # 1) JSON alanları
    s = str(row.get("image_paths","") or "").strip()
    if s:
        paths = [p.strip() for p in s.split(";") if p.strip()]
    else:
        rp = str(row.get("rep_image_path","") or "").strip()
        paths = [rp] if rp else []
    # 2) Düşerse klasörden seç
    if not paths and images_root:
        pid = str(row.get("product_id",""))
        paths = pick_from_dir(images_root, pid)
    return paths

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", required=True,
                    help="ayakkabilar.jsonl / catalog_enriched.jsonl / csv")
    ap.add_argument("--ckpt", required=True,
                    help="eğitilmiş head (clip_head_epochX.pt)")
    ap.add_argument("--out", default="data/prepared",
                    help="çıktı klasörü")
    ap.add_argument("--images-root", default="", help="görsellerin kök klasörü")
    ap.add_argument("--rep-policy", choices=["rep","avg"], default="avg",
                    help="rep=tek temsilci, avg=tüm açılar ortalaması")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    images_root = Path(args.images_root).resolve() if args.images_root else None

    # CLIP backbone (safetensors)
    clip = CLIPModel.from_pretrained(
        MODEL_ID, use_safetensors=True, local_files_only=False
    ).to(device).eval()
    proc = CLIPProcessor.from_pretrained(MODEL_ID, local_files_only=False)

    # Head
    head = ImageProjHead(512).to(device).eval()
    sd = torch.load(args.ckpt, map_location=device).get("state_dict")
    head.load_state_dict(sd, strict=False)

    # Katalog oku
    cat_path = Path(args.catalog)
    if cat_path.suffix.lower() == ".jsonl":
        rows = []
        with open(cat_path, "r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip(): rows.append(json.loads(ln))
        df = pd.DataFrame(rows)
    elif cat_path.suffix.lower() == ".csv":
        df = pd.read_csv(cat_path)
    else:
        df = pd.read_parquet(cat_path)

    # Zorunlu alanlar
    if "product_id" not in df.columns:
        raise SystemExit("catalog dosyasında 'product_id' kolonunu bulamadım.")

    df["product_id"] = df["product_id"].astype(str)

    # Embed
    Z = []
    ROW_IDX = []
    META = []   # app ile uyum için (pid, brand, category, color vs.)
    for i, row in tqdm(df.iterrows(), total=len(df), desc="Embedding FT"):
        pid = str(row.get("product_id",""))
        paths = row_paths(row, images_root)
        if args.rep_policy == "rep":
            paths = paths[:1]

        imgs = [load_img(p) for p in paths if p]
        if not imgs:   # hiçbir görsel yoksa 0 vektör
            vec = np.zeros((512,), dtype="float32")
        else:
            with torch.no_grad():
                inputs = proc(images=imgs, return_tensors="pt").to(device)
                f = clip.get_image_features(**inputs)      # (M,512)
                f = f / f.norm(dim=-1, keepdim=True)
                f = head(f)                                # (M,512)
                v = f.mean(dim=0) if f.ndim == 2 else f
                v = v / (v.norm() + 1e-9)
                vec = v.detach().cpu().numpy().astype("float32")

        Z.append(vec)
        ROW_IDX.append(i)
        # META'yı en azından pid/brand/category/color ile doldur
        META.append({
            "product_id": pid,
            "brand": row.get("brand"),
            "category": row.get("category"),
            "color": row.get("color") or row.get("color_norm"),
        })

    Z = np.vstack(Z).astype("float32")
    ROW_IDX = np.array(ROW_IDX, dtype="int32")
    np.savez_compressed(out_dir / "img_embeds.npz",
                        Z=Z, ROW_IDX=ROW_IDX, META=np.array(META, dtype=object))
    df.to_parquet(out_dir / "dataset.parquet", index=False)
    print(f"✅ OK -> {out_dir/'img_embeds.npz'}  Z={Z.shape}  zeros={(Z==0).all(axis=1).sum()}")

if __name__ == "__main__":
    main()
