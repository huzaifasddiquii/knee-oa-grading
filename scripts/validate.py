"""Model validation: test-set metrics, robustness to internet-style image changes, two-knee X-rays.
Usage: python scripts/validate.py <test_dir with sub-folders 0..4>"""
import glob, os, sys, time, random
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from knee_engine import KneeEngine

root = sys.argv[1]
e = KneeEngine()
files = sorted(glob.glob(os.path.join(root, "*", "*")))
labels = np.array([int(os.path.basename(os.path.dirname(f))) for f in files])
png = lambda im: cv2.imencode(".png", im)[1].tobytes()

def grade_direct(gray):
    _, rgb = e.model_input(gray)
    p, _ = e.predict(rgb)
    return p

t = time.time()
P = np.array([grade_direct(cv2.imread(f, 0)) for f in files]); pred = P.argmax(1)
print(f"graded {len(files)} test X-rays in {time.time() - t:.0f}s")
acc = (pred == labels).mean(); w1 = (abs(pred - labels) <= 1).mean()
oa = ((pred >= 2) == (labels >= 2)).mean()
lvl = lambda g: np.where(g <= 1, 0, np.where(g == 2, 1, 2))
print(f"5-grade exact accuracy {100*acc:.1f}% | within +-1 grade {100*w1:.1f}%")
print(f"OA yes/no (KL>=2) accuracy {100*oa:.1f}% | 3 levels (0-1 / 2 / 3-4) {100*(lvl(pred)==lvl(labels)).mean():.1f}%")
for k in range(5):
    m = labels == k
    print(f"  KL {k}: n={m.sum():4d} recall {100*(pred[m]==k).mean():5.1f}%  predicted as {np.bincount(pred[m], minlength=5)}")
sev = ((labels >= 3)); print(f"KL 3-4 detected as KL>=3: {100*(pred[sev]>=3).mean():.1f}%; KL 4 graded >=3: {100*(pred[labels==4]>=3).mean():.1f}%")

# ---------------- robustness: internet-style changes on a stratified subset
random.seed(0)
idx = [i for k in range(5) for i in random.sample(list(np.nonzero(labels == k)[0]), min(25, (labels == k).sum()))]
def jpeg(g, q): return cv2.imdecode(cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 0)
def zoomout(g):
    h, w = g.shape; c = np.zeros((int(h * 1.8), int(w * 1.5)), np.uint8); y, x = int(h * 0.4), int(w * 0.25)
    c[y:y + h, x:x + w] = g; return c
def text(g):
    g = g.copy(); cv2.putText(g, "R", (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.3, 255, 3); cv2.putText(g, "AP STANDING", (60, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1); return g
def rot(g, a): h, w = g.shape; return cv2.warpAffine(g, cv2.getRotationMatrix2D((w/2, h/2), a, 1.0), (w, h), borderMode=cv2.BORDER_CONSTANT)
def inv(g): return 255 - g
variants = {
    "original": lambda g: g, "brighter": lambda g: cv2.convertScaleAbs(g, alpha=1.0, beta=40),
    "darker": lambda g: cv2.convertScaleAbs(g, alpha=1.0, beta=-40), "low contrast": lambda g: cv2.convertScaleAbs(g, alpha=0.6, beta=50),
    "JPEG q25": lambda g: jpeg(g, 25), "blur": lambda g: cv2.GaussianBlur(g, (5, 5), 1.5),
    "upscaled 3x": lambda g: cv2.resize(g, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC),
    "rotated 10deg": lambda g: rot(g, 10), "text labels": text, "zoomed out (black border)": zoomout, "inverted (negative)": inv,
}
print("\nRobustness on", len(idx), "test X-rays (through the full app pipeline):")
for name, fn in variants.items():
    ok = w1c = rej = 0
    for i in idx:
        r = e.analyse(png(fn(cv2.imread(files[i], 0))))
        if not r["knees"] or r["knees"][0].get("probs") is None:
            rej += 1; continue
        g = int(np.argmax(r["knees"][0]["probs"])); ok += g == labels[i]; w1c += abs(g - labels[i]) <= 1
    n = len(idx)
    print(f"  {name:28s} exact {100*ok/n:5.1f}%  within+-1 {100*w1c/n:5.1f}%  rejected {100*rej/n:4.1f}%")

# ---------------- two knees in one picture
print("\nTwo knees side by side (different grades):")
pairs = 0; bil = 0; both = 0; single_pred = dict(zip(range(len(files)), pred))
random.seed(1)
for _ in range(60):
    i, j = random.sample(range(len(files)), 2)
    a, b = cv2.imread(files[i], 0), cv2.imread(files[j], 0)
    im = np.hstack([a, np.full((a.shape[0], 25), 15, np.uint8), b])
    r = e.analyse(png(im)); pairs += 1
    if r["mode"] == "bilateral" and len(r["knees"]) == 2:
        bil += 1
        g1, g2 = (int(np.argmax(k["probs"])) for k in r["knees"])
        both += (g1 == single_pred[i]) and (g2 == single_pred[j])
print(f"  split into two knees: {100*bil/pairs:.0f}% | both grades equal to grading each knee alone: {100*both/max(bil,1):.0f}% of split pairs")
