"""Paints simple metal knee implants (and screws) onto real knee X-rays, for testing the implant check only."""
import cv2, numpy as np

def paint(g, kind="total", side="left", seed=0, level=252):
    r = np.random.default_rng(seed)
    g = g.copy(); h, w = g.shape
    m = np.zeros_like(g)
    jy = int(h * r.uniform(0.44, 0.52))                 # joint line
    cx = w // 2
    def femoral(x0, x1):
        # curved condyle cap: filled ellipse arc band above the joint line
        cv2.ellipse(m, ((x0 + x1) // 2, jy - int(0.04 * h)), ((x1 - x0) // 2, int(0.13 * h)), 0, 0, 180, 255, -1)
        cv2.rectangle(m, (x0 + int(0.03 * w), jy - int(0.16 * h)), (x1 - int(0.03 * w), jy - int(0.04 * h)), 255, -1)
        cv2.ellipse(m, ((x0 + x1) // 2, jy - int(0.10 * h)), ((x1 - x0) // 2 - int(0.07 * w), int(0.08 * h)), 0, 0, 360, 0, -1)
    def tibial(x0, x1, stem=True):
        cv2.rectangle(m, (x0, jy + int(0.05 * h)), (x1, jy + int(0.085 * h)), 255, -1)
        if stem:
            sx = (x0 + x1) // 2
            cv2.rectangle(m, (sx - int(0.035 * w), jy + int(0.08 * h)), (sx + int(0.035 * w), jy + int(0.27 * h)), 255, -1)
    if kind == "total":
        femoral(int(0.18 * w), int(0.82 * w)); tibial(int(0.16 * w), int(0.84 * w))
    else:
        x0, x1 = (int(0.15 * w), int(0.48 * w)) if side == "left" else (int(0.52 * w), int(0.85 * w))
        femoral(x0, x1); tibial(x0, x1, stem=False)
    m = cv2.GaussianBlur(m, (3, 3), 0).astype(np.float32) / 255
    out = g.astype(np.float32) * (1 - m) + (level + r.normal(0, 1.5, g.shape)) * m
    return np.clip(out, 0, 255).astype(np.uint8)


def screws(g, seed=0):
    """Two straight screws below the joint, like fracture fixation hardware."""
    r = np.random.default_rng(seed)
    g = g.copy(); h, w = g.shape
    m = np.zeros_like(g)
    for k in range(2):
        y = int(h * (0.74 + 0.08 * k))
        cv2.line(m, (int(0.1 * w), y), (int(0.85 * w), y + int(r.uniform(-6, 6))), 255, max(4, w // 30))
    g[m > 0] = 252
    return g
