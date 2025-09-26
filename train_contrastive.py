#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Contrastive fine-tuning (SupCon) for FLO ürün görselleri.
- Aynı ürüne ait resimler yakın, farklı ürünler uzak olacak şekilde baş (projection head) eğitir.
- CLIP image encoder dondurulur; sadece baş optimize edilir.
- Girdi : train_manifest.jsonl  veya make_pairs.py ile üretilmiş manifest
- Çıktı : checkpoints/clip_head_epoch*.pt
"""

import json, random
from pathlib import Path
from typing import List
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from transformers import CLIPModel, CLIPProcessor

MANIFEST = "train_manifest.jsonl"          # veya data/pairs.all.jsonl
MODEL_ID = "openai/clip-vit-base-patch32"
OUT_DIR  = Path("checkpoints"); OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------- Data Augmentation ----------
train_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomGrayscale(p=0.1),
])

def pil_open(p: str) -> Image.Image:
    try:
        return Image.open(p).convert("RGB")
    except:
        return Image.new("RGB", (224, 224), (0, 0, 0))  # bozuk dosya için dummy

class PairDataset(Dataset):
    """
    Manifest her satır:
    {"product_id": "...", "images": ["...jpg", "...jpg", ...]}
    """
    def __init__(self, manifest_path: str):
        self.items = []
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                imgs = [p for p in obj.get("images", []) if Path(p).exists()]
                if len(imgs) >= 2:
                    self.items.append({"pid": str(obj["product_id"]), "images": imgs})
        uniq = sorted({it["pid"] for it in self.items})
        self.lbl = {p: i for i, p in enumerate(uniq)}

    def __len__(self): return len(self.items)

    def __getitem__(self, idx):
        it = self.items[idx]
        a, b = random.sample(it["images"], k=2)
        im1 = train_tf(pil_open(a))
        im2 = train_tf(pil_open(b))
        y   = self.lbl[it["pid"]]
        return im1, im2, y

class SupConLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.t = temperature
    def forward(self, feats: torch.Tensor, labels: torch.Tensor):
        sim = feats @ feats.t() / self.t
        labels = labels.view(-1, 1)
        mask = (labels == labels.t()).float().to(feats.device)
        logits_mask = torch.ones_like(mask) - torch.eye(mask.size(0), device=feats.device)
        mask = mask * logits_mask
        exp_sim = torch.exp(sim) * logits_mask
        log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-12)
        mean_log_prob_pos = (mask * log_prob).sum(dim=1) / (mask.sum(dim=1) + 1e-12)
        return -(mean_log_prob_pos.mean())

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

def collate(batch):
    im1, im2, y = zip(*batch)
    y = torch.tensor(y, dtype=torch.long)
    return list(im1), list(im2), y

def load_clip(device="cpu"):
    """
    CLIP backbone'u safetensors ile yükler.
    torch >=2.6 zorunluluğunu atlamak için kullanılır.
    """
    try:
        model = CLIPModel.from_pretrained(
            MODEL_ID,
            use_safetensors=True,
            local_files_only=True
        ).to(device).eval()
        processor = CLIPProcessor.from_pretrained(
            MODEL_ID,
            local_files_only=True
        )
    except Exception:
        model = CLIPModel.from_pretrained(
            MODEL_ID,
            use_safetensors=True,
            local_files_only=False
        ).to(device).eval()
        processor = CLIPProcessor.from_pretrained(
            MODEL_ID,
            local_files_only=False
        )
    return model, processor

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ds = PairDataset(MANIFEST)
    if len(ds) < 32:
        raise SystemExit("Yeterli veri yok. Manifesti kontrol et (>=32 önerilir).")

    N = 32  # batch başına ürün sayısı (toplam 2N görsel)

    dl = DataLoader(ds, batch_size=N, shuffle=True,
                    num_workers=0, drop_last=True, collate_fn=collate)

    clip, proc = load_clip(device)
    for p in clip.parameters():
        p.requires_grad = False  # backbone dondur

    head = ImageProjHead(512).to(device)
    opt  = optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = SupConLoss(temperature=0.07)

    EPOCHS = 5
    for ep in range(1, EPOCHS + 1):
        head.train()
        run_loss = 0.0
        for im1, im2, y in tqdm(dl, desc=f"Epoch {ep}/{EPOCHS}"):
            ims = list(im1) + list(im2)
            labels = torch.cat([y, y], dim=0)
            inputs = proc(images=ims, return_tensors="pt").to(device)

            with torch.no_grad():
                feats = clip.get_image_features(**inputs)
                feats = feats / feats.norm(dim=-1, keepdim=True)

            feats = head(feats)
            loss  = crit(feats, labels.to(device))

            opt.zero_grad()
            loss.backward()
            opt.step()
            run_loss += loss.item()

        avg = run_loss / max(1, len(dl))
        ckpt = OUT_DIR / f"clip_head_epoch{ep}.pt"
        torch.save({"state_dict": head.state_dict()}, ckpt)
        print(f"Epoch {ep}: loss={avg:.4f} | saved: {ckpt}")

if __name__ == "__main__":
    main()
