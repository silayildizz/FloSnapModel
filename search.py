import argparse, json, numpy as np
from PIL import Image
import torch
from transformers import CLIPModel, CLIPProcessor
from feature_scoring import feature_bonus


NPZ = "index_clip.npz"

def load_clip(device):
    m = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
    p = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    m.eval(); 
    return m, p

def img2vec(model, proc, pil, device):
    inp = proc(images=pil, return_tensors="pt").to(device)
    with torch.no_grad():
        v = model.get_image_features(**inp)
        v = v / v.norm(dim=-1, keepdim=True)
    return v.squeeze(0).cpu().numpy().astype("float32")

def pid_vec(model, proc, meta, device):
    vecs=[]
    for p in meta.get("image_paths",[])[:4]:
        try: 
            vecs.append(img2vec(model, proc, Image.open(p).convert("RGB"), device))
        except: 
            pass
    if not vecs: 
        return None
    v=np.mean(np.vstack(vecs),0)
    v=v/(np.linalg.norm(v)+1e-12)
    return v.astype("float32")

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--query_image", type=str)
    ap.add_argument("--query_pid", type=str)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--alpha", type=float, default=1.0)
    args=ap.parse_args()

    npz = np.load(NPZ, allow_pickle=True)
    E   = npz["embeddings"].astype("float32")
    ids = npz["ids"].astype(str)
    meta = json.loads(npz["meta"].item())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, proc = load_clip(device)

    if args.query_pid:
        qm = meta[args.query_pid]
        q  = pid_vec(model, proc, qm, device); qmeta = qm
    elif args.query_image:
        q  = img2vec(model, proc, Image.open(args.query_image).convert("RGB"), device)
        qmeta = {"brand":"","color":"","outer_material":"","inner_material":""}
    else:
        raise SystemExit("⚠️ --query_image veya --query_pid vermelisin")

    sims = E @ q
    bonus = np.array([feature_bonus(qmeta, meta.get(pid, {})) for pid in ids], dtype="float32")
    final = args.alpha * sims + bonus

    idx = np.argsort(-final)[:args.topk]
    print(f"Top{args.topk} sonuç:")
    for r,i in enumerate(idx,1):
        pid=ids[i]; m=meta.get(pid,{})
        print(f"{r:2d}. {pid} | score={final[i]:.4f} | img={sims[i]:.4f} + feat={bonus[i]:.4f} | {m.get('brand','')} | {m.get('color','')} | {m.get('url','')}")
