#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
flo_diag.py — FloSnap benzerlik bozulmalarını HIZLI teşhis aracı.

Kullanım (örnek):
    python flo_diag.py --npz data/prepared/img_embeds.npz --faiss data/prepared/flo_index.faiss

Opsiyonlar:
    --k      : self-retrieval testi için kaç örnek (default 20)
    --seed   : rastgelelik tohumu (default 0)
"""
import argparse, sys, os, math, json, random
import numpy as np

try:
    import faiss
except Exception as e:
    print("[ERR] faiss import edilemedi:", e)
    sys.exit(1)

def p(*a): print(*a, flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True, help="img_embeds.npz yolu")
    ap.add_argument("--faiss", required=True, help="FAISS index yolu")
    ap.add_argument("--k", type=int, default=20, help="Self-retrieval örnek sayısı")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if not os.path.exists(args.npz):
        p(f"[ERR] NPZ bulunamadı: {args.npz}"); sys.exit(2)
    if not os.path.exists(args.faiss):
        p(f"[ERR] FAISS bulunamadı: {args.faiss}"); sys.exit(2)

    # --- NPZ yükle
    try:
        arr = np.load(args.npz, allow_pickle=True)
        if "Z" not in arr.files:
            p("[ERR] NPZ içinde 'Z' yok!"); sys.exit(2)
        Z = arr["Z"].astype("float32")
    except Exception as e:
        p("[ERR] NPZ yüklenemedi:", e); sys.exit(2)

    N, D = Z.shape
    p(f"[OK] Z: shape={Z.shape}, dtype={Z.dtype}")

    # Finite / NaN kontrol
    finite_ratio = float(np.isfinite(Z).sum()) / Z.size
    if finite_ratio < 1.0:
        p(f"[FAIL] Z içinde NaN/Inf var! finite_ratio={finite_ratio:.6f}")
    else:
        p("[OK] Z NaN/Inf yok.")

    # Norm istatistikleri
    nrm = np.linalg.norm(Z, axis=1)
    n_min, n_mean, n_max = float(nrm.min()), float(nrm.mean()), float(nrm.max())
    p(f"[INFO] ||Z|| min/mean/max = {n_min:.6f} / {n_mean:.6f} / {n_max:.6f}")

    # --- FAISS index yükle
    try:
        idx = faiss.read_index(args.faiss)
    except Exception as e:
        p("[ERR] FAISS index okunamadı:", e); sys.exit(2)

    ntotal = getattr(idx, "ntotal", None)
    d = getattr(idx, "d", D)
    metric_type = getattr(idx, "metric_type", None)  # 0:L2, 1:IP
    metric_name = {0:"L2", 1:"IP"}.get(metric_type, str(metric_type))

    p(f"[OK] FAISS: d={d}, ntotal={ntotal}, metric={metric_name}")

    # Boyut/doğrulama
    if ntotal != N:
        p(f"[FAIL] Index.ntotal ({ntotal}) != Z.shape[0] ({N})  -> INDEX MİSMATCH")
    else:
        p("[OK] Index.ntotal Z ile aynı.")

    if d != D:
        p(f"[FAIL] Index.d ({d}) != Z.shape[1] ({D}) -> DİM MİSMATCH")

    # Dominant vektör (norm) uyarısı (IP index + normalize edilmemiş katalog)
    dominant_warn = False
    if metric_type == 1:  # IP
        # Unit-norm değilse (mean~1 ve max<=~1.2 bekleriz)
        if not (0.9 <= n_mean <= 1.1) or n_max > 1.3:
            p("[WARN] IP index + katalog unit-norm görünmüyor. Cosine yerine 'norm büyük' vektörleri öne atıyor olabilir.")
            dominant_warn = True

    # Self-retrieval (kendi satırını buluyor mu?)
    k = max(1, min(args.k, N))
    rng = np.random.default_rng(args.seed)
    rows = rng.choice(N, size=k, replace=False)
    Q = Z[rows]  # normalize etmiyoruz -> tam eşleşme bekleriz
    Q = np.ascontiguousarray(Q.astype("float32"))
    D_, I_ = idx.search(Q, 1)
    ok = int((I_.reshape(-1) == rows).sum())
    p(f"[TEST] Self-retrieval top1 isabet: {ok}/{k}")

    if ok < k:
        p("[FAIL] Self-retrieval hatalı -> Index/Z uyumu bozuk veya index yanlış metrikle kurulu.")
    else:
        p("[OK] Self-retrieval sağlam (index & Z uyumlu görünüyor).")

    # Aynı sonuçları döndürme testi (50 sorguda top1 tekrar oranı)
    m = min(50, N)
    test_rows = rng.choice(N, size=m, replace=False)
    Q2 = Z[test_rows].astype("float32")
    D2, I2 = idx.search(Q2, 1)
    counts = {}
    for t in I2.reshape(-1): counts[int(t)] = counts.get(int(t), 0) + 1
    max_id, max_freq = max(counts.items(), key=lambda kv: kv[1])
    p(f"[INFO] En sık çıkan top1 id: {max_id} -> {max_freq}/{m} kez")

    same_top1_problem = (max_freq / float(m)) > 0.4  # 40%+ aynı ise şüpheli
    if same_top1_problem:
        p("[WARN] Farklı sorgularda sürekli aynı ürün top1 geliyor. Norm/metric hatası veya katalogta tekilleştirme sorunu olabilir.")

    # Özet teşhis
    p("\n==== DIAGNOZ ====")
    problems = []
    if ntotal != N: problems.append("INDEX_MISMATCH (ntotal != N)")
    if d != D: problems.append("DIM_MISMATCH (index.d != Z dim)")
    if finite_ratio < 1.0: problems.append("NPZ_NAN_INF")
    if ok < k: problems.append("SELF_RETRIEVAL_FAIL")
    if dominant_warn: problems.append("IP_WITHOUT_UNIT_NORM")
    if same_top1_problem: problems.append("REPEATED_TOP1")

    if not problems:
        p("Muhtemel sorun KATALOG/INDEX tarafında gözükmüyor.")
        p("Büyük olasılıkla SORGU tarafı (encode) ile KATALOG embed pipeline'ı UYUŞMUYOR ya da Streamlit cache eski modeli tutuyor.")
        p("-> Çözüm: Sorgu vektörünü unit-norm yap, katalog ile aynı model/head/processor kullan, cache'i temizle.")
    else:
        for pr in problems:
            p(f"- {pr}")

        p("\n== ÖNERİLEN HIZLI DÜZELTME ==")
        if ("INDEX_MISMATCH (ntotal != N)" in problems) or ("DIM_MISMATCH (index.d != Z dim)" in problems) or ("SELF_RETRIEVAL_FAIL" in problems):
            p("* Index'i IP + unit-norm ile yeniden kur:")
            p("  python - <<'PY'")
            p("  import numpy as np, faiss")
            p("  arr=np.load('"+args.npz+"', allow_pickle=True)")
            p("  Z=arr['Z'].astype('float32'); Z/= (np.linalg.norm(Z,axis=1,keepdims=True)+1e-12)")
            p("  Z=np.ascontiguousarray(Z); idx=faiss.IndexFlatIP(Z.shape[1]); idx.add(Z)")
            p("  faiss.write_index(idx, '"+args.faiss+"'); print('OK:', idx.ntotal)")
            p("  PY")
        if "IP_WITHOUT_UNIT_NORM" in problems or "REPEATED_TOP1" in problems:
            p("* Kataloğu unit-norm yapıp IP index kullanın (üst komut).")
            p("* Aşırı büyük normlu outlier'ları kontrol edin; Z norm max çok yüksekse yeniden üretin.")
        if "NPZ_NAN_INF" in problems:
            p("* NaN/Inf üretiminin kaynağını (baş/ckpt, preprocess) kontrol edin; sorguda da np.isfinite(q).all() guard ekleyin.")

if __name__ == "__main__":
    main()
