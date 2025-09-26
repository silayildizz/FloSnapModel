#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
FloSnap - Veri Önizleme Scripti
dataset.parquet ve img_embeds.npz dosyalarının özetini gösterir.
Ayrıca ilk 200 satırı sample_catalog.csv olarak kaydeder.
"""

import pandas as pd
import numpy as np
from pathlib import Path

PARQUET = Path("data/prepared/dataset.parquet")
NPZ     = Path("data/prepared/img_embeds.npz")

def main():
    if not PARQUET.exists():
        print(f"[ERR] Parquet bulunamadı: {PARQUET}")
        return
    if not NPZ.exists():
        print(f"[ERR] NPZ bulunamadı: {NPZ}")
        return

    # 1) Parquet dosyası oku
    df = pd.read_parquet(PARQUET)
    print("=== dataset.parquet ===")
    print("Şekil:", df.shape)
    print("Sütunlar:", list(df.columns))
    print("\nİlk 5 satır:")
    print(df.head(5))
    print("\nSplit dağılımı:")
    print(df["split"].value_counts(dropna=False))

    # 2) Embedding dosyası oku
    arr = np.load(NPZ)
    print("\n=== img_embeds.npz ===")
    print("Anahtarlar:", arr.files)
    X = arr["img_embeds"]
    print("img_embeds shape:", X.shape, X.dtype)

    # 3) Örnek CSV kaydet
    out = Path("sample_catalog.csv")
    df.head(1000).to_csv(out, index=False)
    print(f"\n[OK] Örnek kaydedildi: {out.resolve()} (ilk 1000 satır)")

if __name__ == "__main__":
    main()
