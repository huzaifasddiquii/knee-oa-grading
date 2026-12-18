"""
Knee replacement (metal implant) detection from a knee X-ray.

Metal implants block almost all X-rays, so on the image they look like large, flat, nearly white
areas with sharp edges, clearly brighter than the bone around them. A normal knee X-ray, even an
over-exposed (washed-out) one, does not show that: its brightest areas fade gradually into the
surrounding bone. The detector therefore looks for bright, flat regions whose edge contrast with
their surroundings is high, and then decides from where the metal sits:

    total knee replacement (TKR)  -> metal at the joint line, across both halves of the joint
    partial knee replacement      -> metal at the joint line, on one half only (unicompartmental)
    other metal hardware          -> screws, plates or wires away from the joint surfaces
                                     (e.g. after a fracture or an osteotomy); the knee can still be graded

A knee with an implant is not graded on the KL scale: the worn joint surfaces were removed during
surgery, so the scale no longer applies.
"""
import cv2
import numpy as np

WORK = 320            # images are analysed at this size (longest side)
MIN_AREA = 0.012      # a metal part must cover at least 1.2% of the image
MIN_CONTRAST = 38     # metal must be this much brighter (0-255) than the band just outside it
MAX_TEXTURE = 9.0     # ...and flat inside (std of the inner pixels)
MIN_TOTAL = 0.03      # all metal parts together must cover at least 3% of the image


def _resize(gray):
    h, w = gray.shape
    s = WORK / max(h, w)
    return cv2.resize(gray, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA), s


def metal_parts(gray):
    """Returns (list of metal components, working image, scale). Each component is a dict with
    mask (bool, working size), area (fraction), contrast, texture and box (x, y, w, h, working size)."""
    g, s = _resize(gray)
    g = cv2.GaussianBlur(g, (3, 3), 0)
    top = float(np.percentile(g, 99.7))
    if top < 150:                               # nothing bright enough to be metal
        return [], g, s
    mask = (g >= top - 14).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    ring_k = np.ones((7, 7), np.uint8)
    inner_k = np.ones((5, 5), np.uint8)
    parts = []
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA] / g.size
        if area < MIN_AREA:
            continue
        comp = (lab == i).astype(np.uint8)
        ring = cv2.dilate(comp, ring_k, iterations=2) - cv2.dilate(comp, ring_k, iterations=1)
        inner = cv2.erode(comp, inner_k)
        if ring.sum() < 20 or inner.sum() < 20:
            continue
        contrast = float(g[comp > 0].mean() - g[ring > 0].mean())
        texture = float(g[inner > 0].std())
        x, y, w, h = (int(v) for v in stats[i, :4])
        parts.append(dict(mask=comp > 0, area=float(area), contrast=contrast, texture=texture, box=(x, y, w, h)))
    return parts, g, s


def _bar_like(p):
    """Straight screw / plate shape: long, thin and filling most of its rotated bounding box."""
    ys, xs = np.nonzero(p["mask"])
    (_, _), (a, b), _ = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
    long_, short = max(a, b), max(min(a, b), 1.0)
    fill = len(xs) / (long_ * short)
    return long_ / short >= 5.5 and fill >= 0.55


def detect(gray):
    """Returns dict(found, kind, side, area, parts, score, mask) where
    kind: "total" (replacement across both halves), "partial" (one half), "hardware" (screws/plates)
    or None; side: "left"/"right" half of the image for a partial replacement;
    mask: metal mask at the input image's size (uint8 0/255) or None."""
    parts, g, s = metal_parts(gray)
    metal = [p for p in parts if p["contrast"] >= MIN_CONTRAST and p["texture"] <= MAX_TEXTURE]
    total = sum(p["area"] for p in metal)
    score = max([p["contrast"] for p in metal], default=0.0)
    if not metal or total < MIN_TOTAL:
        return dict(found=False, kind=None, side=None, area=total, parts=parts, score=score, mask=None)

    h, w = g.shape
    full = np.zeros(g.shape, np.uint8)
    for p in metal:
        full[p["mask"]] = 255
    mask = cv2.resize(full, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)

    # a replacement sits on the joint surfaces (middle band of a knee picture) and has at least one
    # component that is not a straight screw or plate (curved femoral cap, tray with a stem)
    zone = np.zeros_like(full); zone[int(0.22 * h):int(0.70 * h)] = 1
    in_zone = float((full[zone > 0] > 0).sum()) / max(1, (full > 0).sum())
    joint_parts = [p for p in metal if (p["mask"] & (zone > 0)).sum() > 0.5 * p["mask"].sum()]
    if in_zone < 0.4 or all(_bar_like(p) for p in joint_parts):
        return dict(found=True, kind="hardware", side=None, area=total, parts=metal, score=score, mask=mask)

    jm = np.zeros_like(full)
    for p in joint_parts:
        jm[p["mask"]] = 255
    ys, xs = np.nonzero(jm)
    left_share = float(np.mean(xs < w / 2))
    span = (xs.max() - xs.min()) / w
    if span >= 0.45 and 0.2 <= left_share <= 0.8:
        kind, side = "total", None
    else:
        kind, side = "partial", ("left" if left_share > 0.5 else "right")
    return dict(found=True, kind=kind, side=side, area=total, parts=metal, score=score, mask=mask)


def outline(gray, mask, colour=(0, 200, 255), thickness=None):
    """RGB copy of the X-ray with the metal outlined and lightly tinted."""
    rgb = np.stack([gray] * 3, axis=-1).copy()
    if mask is None:
        return rgb
    t = thickness or max(2, int(min(gray.shape) / 160))
    tint = rgb.copy()
    tint[mask > 0] = (0.55 * tint[mask > 0] + 0.45 * np.array(colour)).astype(np.uint8)
    contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(tint, contours, -1, colour, t)
    return tint
