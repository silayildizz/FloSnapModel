#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FloSnap - Katalog Zenginleştirici (JSONL only)
Girdi:
  - ayakkabilar.jsonl               # satır başı 1 ürün
  - ayakkabi_resimleri/<product_id> # yerel görseller (jpg/jpeg/png/webp)
Çıktı:
  - catalog_enriched.jsonl          # her ürün satırına rep_image_path + image_paths eklendi
  - catalog_meta.json               # sayımlar/istatistikler
"""

import json
from pathlib import Path
from datetime import datetime

# ======= Yapılandırma =======
JSON_PATH    = Path("ayakkabilar.jsonl")
IMAGES_ROOT  = Path("ayakkabi_resimleri")
OUT_JSONL    = Path("catalog_enriched.jsonl")
OUT_META     = Path("catalog_meta.json")
# ============================

VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

def read_jsonl(p: Path):
    items = []
    with p.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                items.append(obj)
            except Exception as e:
                print(f"[WARN] {p.name} satır {i} parse edilemedi: {e}")
    return items

def list_images_for_pid(pid: str):
    d = IMAGES_ROOT / pid
    if not d.is_dir():
        return []
    imgs = [p for p in d.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTS]
    # isim bazlı stabil sıralama
    imgs.sort(key=lambda x: x.name.lower())
    # göreli yollar yaz (taşınabilirlik için)
    rel = [str(p if not p.is_absolute() else p.relative_to(Path.cwd())) for p in imgs]
    return rel

def pick_rep(img_paths):
    """_f1/front/_a1 içeren varsa onu seç; yoksa ilkini; hiç yoksa ''."""
    for s in img_paths:
        l = s.lower()
        if "_f1" in l or "front" in l or "_a1" in l:
            return s
    return img_paths[0] if img_paths else ""

def main():
    if not JSON_PATH.exists():
        raise SystemExit(f"[ERR] JSONL bulunamadı: {JSON_PATH}")
    if not IMAGES_ROOT.exists():
        raise SystemExit(f"[ERR] Görsel klasörü bulunamadı: {IMAGES_ROOT}")

    items = read_jsonl(JSON_PATH)
    if not items:
        raise SystemExit("[ERR] JSONL boş veya okunamadı.")

    # Aynı PID birden fazla satır varsa görseli olanı tercih et
    chosen = {}  # pid -> dict(item=..., image_paths=[...], rep=..., has_imgs=bool)
    missing_dirs = 0
    zero_img = 0

    # önce tüm PID’ler için görselleri hazırla
    # (böylece hangi satırı seçeceğimize karar verirken görsel bilgimiz hazır olacak)
    for it in items:
        pid = str((it.get("product_id") or it.get("id") or "")).strip()
        if not pid:
            continue
        imgs = list_images_for_pid(pid)
        has_imgs = len(imgs) > 0

        if not (IMAGES_ROOT / pid).exists():
            missing_dirs += 1
        if not has_imgs:
            zero_img += 1

        rep = pick_rep(imgs)
        # seçme kuralı: daha önce seçilmemişse al; seçilmişse görseli olanı tercih et
        if (pid not in chosen) or (not chosen[pid]["has_imgs"] and has_imgs):
            chosen[pid] = {"item": it, "image_paths": imgs, "rep": rep, "has_imgs": has_imgs}

    # Zenginleştirilmiş JSONL yaz
    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with OUT_JSONL.open("w", encoding="utf-8") as w:
        for pid, rec in chosen.items():
            it = dict(rec["item"])  # kopya
            it["rep_image_path"] = rec["rep"]              # string (boş olabilir)
            it["image_paths"]    = ";".join(rec["image_paths"])  # ; ile ayrılmış liste
            w.write(json.dumps(it, ensure_ascii=False) + "\n")
            written += 1

    # Meta yaz
    meta = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "jsonl_path": str(JSON_PATH.resolve()),
        "images_root": str(IMAGES_ROOT.resolve()),
        "jsonl_total_lines": len(items),
        "unique_products_written": written,
        "products_with_zero_images": zero_img,
        "missing_product_dirs": missing_dirs,
        "enriched_jsonl_path": str(OUT_JSONL.resolve()),
    }
    OUT_META.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"✅ {OUT_JSONL.name} yazıldı (ürün: {written})")
    print(f"✅ {OUT_META.name} yazıldı")

if __name__ == "__main__":
    main()
