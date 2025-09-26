#!/usr/bin/env python3
# -*- modeli eğitmeye hazırlayan dosya  -*-
import pandas as pd, json
from pathlib import Path

CATALOG = "catalog_overview.csv"
OUT = Path("catalog_enriched.jsonl")

def main():
    df = pd.read_csv(CATALOG)
    # yalnızca train split
    df = df[df["split"]=="train"].copy()

    n_total = 0
    n_written = 0
    with OUT.open("w", encoding="utf-8") as f:
        for _, r in df.iterrows():
            pid = str(r["product_id"])
            # image_paths ; ile ayrılmış
            paths = []
            s = str(r.get("image_paths","") or "")
            if s.strip():
                paths = [p for p in s.split(";") if p.strip()]
            else:
                rp = str(r.get("rep_image_path","") or "")
                if rp: paths = [rp]

            paths = [p for p in paths if Path(p).exists()]
            n_total += 1
            if len(paths) >= 2:
                f.write(json.dumps({"product_id": pid, "images": paths}, ensure_ascii=False) + "\n")
                n_written += 1

    print(f"Toplam train ürün: {n_total}")
    print(f'En az 2 görseli olan ve yazılan: {n_written}')
    print(f"OK -> {OUT.resolve()}")

if __name__ == "__main__":
    main()
