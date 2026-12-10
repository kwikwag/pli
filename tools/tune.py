"""Quick parameter tuning on a small image subset (BD-rate vs JPEG on SSIMULACRA2 and PSNR)."""
import itertools, json, os, sys
from multiprocessing import Pool
import numpy as np
from PIL import Image
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "bench"))
import bench as B, analyze as A
from pli import common as C, encoder as E

IMGS = [3, 8, 19]          # tuning subset
S16 = [int(x) for x in os.environ.get("S16", "700,420,260,160,100").split(",")]

def ref():
    path = os.path.join(ROOT, "out", "tune_ref.json")
    if os.path.exists(path):
        return json.load(open(path))
    with Pool(4) as p:
        r = p.map(B.job, [("jpeg", i, q) for i in IMGS for q in [10, 20, 35, 50, 65, 80, 90, 95]])
    json.dump(r, open(path, "w")); return r

def pjob(a):
    i, s16, kw = a
    img = np.array(Image.open(os.path.join(B.KODAK, f"kodim{i:02d}.png")).convert("RGB"))
    tabs = [C.TansTable(f) for f in C.load_tables(B.tables_for(i))]
    data, _ = E.encode(img, s16, tabs, **kw)
    out = B.pli_decode(data, i)[0]
    return dict(codec="pli", img=i, q=s16, bpp=len(data)*8/img.shape[0]/img.shape[1], psnr=B.y_psnr(img, out), ssimu2=B.ssimu2(img, out))

def evaluate(kw, pool):
    rd = ref() + pool.map(pjob, [(i, s, kw) for i in IMGS for s in S16])
    res = {}
    for m in ("ssimu2", "psnr"):
        res[m] = A.bd_rate(A.curves(rd, "jpeg", m), A.curves(rd, "pli", m))[0]
    return res

if __name__ == "__main__":
    grid = json.loads(sys.argv[1])  # {"lw16":[..], ...}
    keys = list(grid)
    with Pool(4) as pool:
        for vals in itertools.product(*[grid[k] for k in keys]):
            kw = dict(zip(keys, vals))
            r = evaluate(kw, pool)
            print(json.dumps(kw), " ssimu2 %+.1f%%  psnr %+.1f%%" % (r["ssimu2"], r["psnr"]), flush=True)
