"""Measures joint space width on the test set: reference values (KL 0), trend per KL grade and
how often the narrower side is the inner (medial) side. Usage: python scripts/calibrate_jsw.py <test_dir>
where <test_dir> has sub-folders 0..4 with the dataset's knee X-rays."""
import glob, os, sys
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from joint_space import measure

root = sys.argv[1]
clahe = cv2.createCLAHE(2.0, (8, 8))
rows = []
for f in sorted(glob.glob(os.path.join(root, "*", "*"))):
    kl = int(os.path.basename(os.path.dirname(f)))
    g = clahe.apply(cv2.resize(cv2.imread(f, 0), (224, 224), interpolation=cv2.INTER_AREA))
    m = measure(g)
    if m and len(m["sides"]) == 2:
        rows.append((kl, m["sides"]["left"]["width"], m["sides"]["right"]["width"], os.path.basename(f)))
print(f"measured both sides on {len(rows)} X-rays")
a = np.array([(r[0], r[1], r[2]) for r in rows])
ref = {"left": float(np.median(a[a[:, 0] == 0, 1])), "right": float(np.median(a[a[:, 0] == 0, 2]))}
print("REFERENCE (median of KL 0):", {k: round(v, 2) for k, v in ref.items()})
for k in range(5):
    s = a[a[:, 0] == k]
    mn = np.minimum(s[:, 1] / ref["left"], s[:, 2] / ref["right"]) * 100
    print(f"KL {k}: n={len(s):4d}  narrowest side = {np.median(mn):5.1f}% of healthy (IQR {np.percentile(mn, 25):.0f}-{np.percentile(mn, 75):.0f})")
from scipy.stats import spearmanr
mn = np.minimum(a[:, 1] / ref["left"], a[:, 2] / ref["right"])
print("Spearman rho (narrowest width vs KL):", round(spearmanr(mn, a[:, 0]).correlation, 3))
# which side narrows: R knee -> medial on image right, L knee -> medial on image left
med = []
for kl, l, r, name in rows:
    if kl >= 2 and name[-5] in "RL":
        narrower = "left" if l / ref["left"] < r / ref["right"] else "right"
        med.append(narrower == ("right" if name[-5] == "R" else "left"))
print(f"KL>=2: narrower side is the medial side (from R/L in file names) in {100 * np.mean(med):.0f}% of {len(med)} knees")
