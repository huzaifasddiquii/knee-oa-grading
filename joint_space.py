"""
Joint space width (JSW) measurement on a knee X-ray, using classic image processing (no extra model).

On a front-view knee X-ray the joint space is the dark band between the bright end of the thigh bone
(femur, above) and the bright top of the shin bone (tibia, below). Cartilage itself is invisible on
X-rays, so when it wears away this dark band becomes thinner: "joint space narrowing", one of the
main signs used for the KL grade.

For each half of the joint (left and right side of the image) the module:
    1. finds the joint line (darkest horizontal band near the middle of the knee picture),
    2. for every second column, finds the femur edge (brightness falls going down) and the tibia edge
       (brightness rises again) as the strongest pair of edges around that line, to a fraction of a pixel,
    3. takes the narrow end of the measured gaps (25th percentile) as that side's joint space width.

Widths are in pixels of the 224 x 224 model input. Without the X-ray's pixel size real millimetres are
unknown, so each width is also given as a percentage of the average width measured the same way on
healthy (KL 0) knees from the test set (`REFERENCE`).
"""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

# median width (pixels at 224 x 224) on healthy KL 0 test X-rays, per image side; measured by
# scripts/calibrate_jsw.py and stored here so the app needs no data at run time
REFERENCE = {"left": 10.7, "right": 10.7}
MIN_EDGE = 4.0          # minimum edge strength (brightness change per pixel, both edges together)
SIDES = {"left": (0.12, 0.38), "right": (0.62, 0.88)}   # column ranges (fraction of width) for each half


def _edges(col, y0, reach):
    """Femur edge (brightness falls going down) and tibia edge (brightness rises) around y0.
    Picks the strongest falling-then-rising pair of edges with sub-pixel precision, or None."""
    d = np.gradient(col)
    a, b = max(1, y0 - reach), min(len(col) - 1, y0 + reach)
    seg = d[a:b]
    best = None
    for i in np.nonzero(seg < 0)[0]:
        rise = seg[i + 1:i + reach]
        if rise.size == 0 or rise.max() <= 0:
            continue
        j = i + 1 + int(np.argmax(rise))
        strength = -seg[i] + seg[j]
        if best is None or strength > best[0]:
            best = (strength, a + i, a + j)
    if best is None or best[0] < MIN_EDGE:
        return None

    def refine(k):                                   # parabola through the gradient peak
        y1, y2, y3 = abs(d[k - 1]), abs(d[k]), abs(d[k + 1])
        den = y1 - 2 * y2 + y3
        return k + (0.5 * (y1 - y3) / den if den != 0 else 0.0)
    return refine(best[1]), refine(best[2])


def measure(gray224):
    """gray224: the CLAHE-enhanced 224 x 224 model input (uint8).
    Returns dict(joint_line, sides={side: dict(width, pct, x, top, bottom, n)}, narrower, ratio)
    or None when the joint could not be measured."""
    g = gray224.astype(np.float32)
    h, w = g.shape
    reach = int(0.12 * h)
    sides, lines = {}, []
    for side, (f0, f1) in SIDES.items():
        c0, c1 = int(f0 * w), int(f1 * w)
        prof = gaussian_filter1d(g[:, c0:c1].mean(axis=1), 3)
        lo, hi = int(0.30 * h), int(0.70 * h)
        y0 = lo + int(np.argmin(prof[lo:hi]))          # this half's joint line
        lines.append(y0)
        rows = []
        for x in range(c0, c1, 2):
            col = gaussian_filter1d(g[:, x - 1:x + 2].mean(axis=1), 1.5)
            e = _edges(col, y0, reach)
            if e is not None:
                rows.append((x, e[0], e[1], e[1] - e[0]))
        if len(rows) < 0.3 * (c1 - c0) / 2:
            continue
        width = float(np.percentile([r[3] for r in rows], 25))
        x, top, bottom, _ = min(rows, key=lambda r: abs(r[3] - width))
        sides[side] = dict(width=width, pct=100 * width / REFERENCE[side], x=int(x), top=float(top),
                           bottom=float(bottom), n=len(rows))
    if not sides:
        return None
    out = dict(joint_line=int(np.mean(lines)), sides=sides, narrower=None, ratio=None)
    if len(sides) == 2:
        l, r = sides["left"]["pct"], sides["right"]["pct"]
        out["ratio"] = float(min(l, r) / max(l, r)) if max(l, r) > 0 else None
        out["narrower"] = "left" if l < r else "right"
    return out


def side_names(knee_side=None):
    """Maps image halves to anatomical names. On a front-view X-ray shown the standard way, the
    inner (medial) side of a RIGHT knee is on the right of the image, and of a LEFT knee on the left."""
    if knee_side == "Right":
        return {"left": "outer (lateral) side", "right": "inner (medial) side"}
    if knee_side == "Left":
        return {"left": "inner (medial) side", "right": "outer (lateral) side"}
    return {"left": "left side of the image", "right": "right side of the image"}


def draw(gray224, m, knee_side=None, scale=3):
    """RGB picture (enlarged by `scale`) with the joint line and the measured gap on each side."""
    big = cv2.resize(gray224, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    rgb = np.stack([big] * 3, axis=-1).copy()
    if not m:
        return rgb
    h, w = big.shape
    y0 = m["joint_line"] * scale
    for x in range(0, w, 18):                                   # dotted joint line
        cv2.line(rgb, (x, y0), (min(w, x + 9), y0), (255, 255, 255), 1, cv2.LINE_AA)
    names = side_names(knee_side)
    for side, s in m["sides"].items():
        narrow = m["narrower"] == side and m["ratio"] is not None and m["ratio"] < 0.8
        col = (230, 60, 50) if narrow else (40, 170, 90)
        x, t, b = int(s["x"] * scale), int(round(s["top"] * scale)), int(round(s["bottom"] * scale))
        cv2.line(rgb, (x - 14, t), (x + 14, t), col, 3, cv2.LINE_AA)
        cv2.line(rgb, (x - 14, b), (x + 14, b), col, 3, cv2.LINE_AA)
        cv2.arrowedLine(rgb, (x, (t + b) // 2), (x, t), col, 2, cv2.LINE_AA, tipLength=0.35)
        cv2.arrowedLine(rgb, (x, (t + b) // 2), (x, b), col, 2, cv2.LINE_AA, tipLength=0.35)
        label = f"{s['pct']:.0f}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
        tx = x + 24 if side == "left" else x - 24 - tw
        ty = (t + b) // 2 + th // 2
        cv2.rectangle(rgb, (tx - 6, ty - th - 6), (tx + tw + 6, ty + 7), (255, 255, 255), -1)
        cv2.rectangle(rgb, (tx - 6, ty - th - 6), (tx + tw + 6, ty + 7), col, 2)
        cv2.putText(rgb, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.75, col, 2, cv2.LINE_AA)
    return rgb
