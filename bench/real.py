"""Size of real dataset images: PNG as published, lossless WebP, JPEG XL lossless (effort 7) and unpng. real.py FOLDER

Needs: pip install imagecodecs"""
import collections, glob, io, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import imagecodecs as ic, numpy as np
from PIL import Image
import unpng

Image.MAX_IMAGE_PIXELS = None
CACHE = "lossless-sizes.json"; SEEN = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
def rivals(f, a):
    k = os.path.basename(f)
    if k not in SEEN: SEEN[k] = [len(ic.webp_encode(a, lossless=True)), len(ic.jpegxl_encode(a, lossless=True, effort=7))]
    return SEEN[k]
def one(f):
    b = open(f, "rb").read(); im = Image.open(io.BytesIO(b))
    if im.format != "PNG": return None
    a = np.asarray(im.convert("RGB")); t = time.perf_counter(); r = unpng.convert(b); t = time.perf_counter() - t
    if r: assert np.array_equal(unpng.decode(r.data), a)
    j = np.asarray(Image.open(io.BytesIO(r.data)).convert("RGB")) if r else a
    return dict(set=os.path.basename(f).split("_")[0], f=os.path.basename(f), size=a.shape[:2], png=len(b), webp=rivals(f, a)[0], jxl=rivals(f, a)[1], ours=len(r.data) if r else len(b), hit=bool(r), pure=bool(r and r.pure), wrong=r.corrected / a[..., 0].size if r else 0, off=int(np.abs(a.astype(int) - j).max()), ms=t * 1000, mp=a[..., 0].size / 1e6)
with ThreadPoolExecutor(6) as ex: R = [x for x in ex.map(one, sorted(glob.glob(sys.argv[1] + "/*"))) if x]
json.dump(SEEN, open(CACHE, "w")); D = collections.defaultdict(list); [D[x["set"]].append(x) for x in R]
print(f"{'set':12}{'images':>7}{'hidden':>8}{'pure':>6}   MB: png   webp    jxl  unpng | vs png  vs jxl | wrong px  worst")
for d, x in [*D.items(), ("ALL hidden", [r for r in R if r["hit"]])]:
    s = lambda k: sum(r[k] for r in x) / 1e6
    print(f"{d:12}{len(x):7}{sum(r['hit'] for r in x):8}{sum(r['pure'] for r in x):6}   {s('png'):7.2f}{s('webp'):7.2f}{s('jxl'):7.2f}{s('ours'):7.2f} | {s('png') / s('ours'):5.2f}x {s('jxl') / s('ours'):6.2f}x | {np.mean([r['wrong'] for r in x]):7.3%} {max(r['off'] for r in x):5}")
print("ms per megapixel", round(sum(r["ms"] for r in R if r["hit"]) / sum(r["mp"] for r in R if r["hit"])), " rejected images:", round(np.median([r["ms"] for r in R if not r["hit"]]), 1), "ms")
for r in [] if len(sys.argv) < 3 else [r for r in R if r["set"] not in ("imagenet", "hateful") and (not r["hit"] or r["ours"] > 0.9 * r["jxl"])]: print("  weak:", r["f"], r["size"], "png", r["png"], "jxl", r["jxl"], "ours", r["ours"], "hit", r["hit"], f"wrong {r['wrong']:.1%}")
