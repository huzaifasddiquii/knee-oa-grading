"""A more natural human figure for the intro film: smooth tapered body parts (no sticks), drawn as a
translucent medical 'hologram' with a faint skeleton inside, so the knee bones are there to zoom into."""
import math

import cairocffi as cairo


def _hexc(h, a=1.0):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)) + (a,)


def _lin(x0, y0, x1, y1, stops):
    g = cairo.LinearGradient(x0, y0, x1, y1)
    for o, c in stops:
        g.add_color_stop_rgba(o, *c)
    return g


def catmull(ctx, pts, closed=True, tension=0.5):
    """Smooth curve through points (Catmull-Rom turned into cubic Beziers)."""
    n = len(pts)
    if n < 3:
        ctx.move_to(*pts[0]); [ctx.line_to(*p) for p in pts[1:]]
        return
    rng = range(n) if closed else range(n - 1)
    ctx.move_to(*pts[0])
    for i in rng:
        p0 = pts[(i - 1) % n] if (closed or i > 0) else pts[0]
        p1, p2 = pts[i], pts[(i + 1) % n]
        p3 = pts[(i + 2) % n] if (closed or i + 2 < n) else pts[-1]
        c1 = (p1[0] + (p2[0] - p0[0]) * tension / 3, p1[1] + (p2[1] - p0[1]) * tension / 3)
        c2 = (p2[0] - (p3[0] - p1[0]) * tension / 3, p2[1] - (p3[1] - p1[1]) * tension / 3)
        ctx.curve_to(c1[0], c1[1], c2[0], c2[1], p2[0], p2[1])
    if closed:
        ctx.close_path()


def limb_outline(pts, widths, cap=0.45):
    """Closed outline of a tapered body part through joint points, with a width at every point."""
    n = len(pts)
    left, right = [], []
    for i, (p, w) in enumerate(zip(pts, widths)):
        a = pts[max(i - 1, 0)]
        b = pts[min(i + 1, n - 1)]
        dx, dy = b[0] - a[0], b[1] - a[1]
        L = math.hypot(dx, dy) or 1
        nx, ny = -dy / L, dx / L
        left.append((p[0] + nx * w / 2, p[1] + ny * w / 2))
        right.append((p[0] - nx * w / 2, p[1] - ny * w / 2))

    def tip(i, j, w):
        dx, dy = pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]
        L = math.hypot(dx, dy) or 1
        return (pts[i][0] + dx / L * w * cap, pts[i][1] + dy / L * w * cap)

    return left + [tip(n - 1, n - 2, widths[-1])] + right[::-1] + [tip(0, 1, widths[0])]


BODY_FILL = _lin(0, 0, 0, 620, [(0, _hexc("#a5f0ff")), (0.45, _hexc("#4f9dff")), (1, _hexc("#6b5cff"))])


def draw_parts(ctx, parts, alpha=0.62, glow="#8fe9ff"):
    """parts: list of closed point lists. Drawn as one union: outer glow, crisp edge, glassy fill."""
    ctx.push_group()
    for width, a in ((22, 0.10), (12, 0.18)):
        for pts in parts:
            catmull(ctx, pts)
            ctx.set_source_rgba(*_hexc(glow, a)); ctx.set_line_width(width); ctx.stroke()
    for pts in parts:
        catmull(ctx, pts)
        ctx.set_source_rgba(*_hexc("#d9fbff", 1)); ctx.set_line_width(4); ctx.stroke()
    for pts in parts:
        catmull(ctx, pts)
        ctx.set_source(BODY_FILL); ctx.fill()
    ctx.pop_group_to_source()
    ctx.paint_with_alpha(alpha)


# ------------------------------------------------------------------ front view, standing (top of head at y = 0)
FRONT_KNEE_R = (40, 446)


def front_parts(breathe=0.0):
    parts = []
    # head and neck
    head = [(0 + 29 * math.cos(a), 38 + 37 * math.sin(a) + (6 if math.sin(a) > 0.6 else 0) * (math.sin(a) - 0.6))
            for a in [i * 2 * math.pi / 24 for i in range(24)]]
    parts.append(head)
    parts.append(limb_outline([(0, 66), (0, 102)], [24, 30], cap=0.2))
    # torso (right half, mirrored)
    half = [(14, 94), (52, 104), (78, 118 + breathe), (84, 138), (74, 165), (70, 200), (58, 252), (60, 282), (66, 306),
            (40, 322), (0, 330)]
    torso = half + [(-x, y) for x, y in reversed(half[:-1])]
    parts.append(torso)
    for s in (1, -1):
        # arm: shoulder, biceps, elbow, forearm, wrist, hand
        parts.append(limb_outline([(s * 80, 128), (s * 87, 180), (s * 92, 236), (s * 97, 280), (s * 101, 322), (s * 103, 352)],
                                  [36, 32, 25, 27, 19, 22]))
        # leg: hip, thigh, knee, calf, ankle
        parts.append(limb_outline([(s * 36, 300), (s * 39, 370), (s * 40, 446), (s * 42, 500), (s * 42, 560), (s * 43, 582)],
                                  [66, 54, 38, 44, 24, 21], cap=0.3))
        # foot (front view: short and wide)
        parts.append(limb_outline([(s * 44, 578), (s * 50, 596)], [26, 22], cap=0.5))
    return parts


def skeleton_front(ctx, alpha=0.35, knee_alpha=None):
    """Faint bones inside the front-view body: spine, ribs, pelvis, femurs, kneecaps, tibias."""
    ka = alpha if knee_alpha is None else knee_alpha
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_source_rgba(1, 1, 1, alpha)
    ctx.set_line_width(5)
    ctx.move_to(0, 100); ctx.line_to(0, 290); ctx.stroke()                         # spine
    ctx.set_line_width(2.5)
    for i in range(6):                                                              # ribs
        y = 140 + i * 17
        for s in (1, -1):
            ctx.move_to(0, y); ctx.curve_to(s * 30, y - 8, s * 56, y + 2, s * (58 - i * 2), y + 16)
    ctx.stroke()
    for s in (1, -1):                                                               # pelvis
        ctx.move_to(0, 300); ctx.curve_to(s * 30, 280, s * 58, 288, s * 52, 312); ctx.curve_to(s * 40, 322, s * 20, 318, 0, 322)
    ctx.stroke()
    ctx.set_source_rgba(1, 1, 1, ka)
    for s in (1, -1):
        ctx.set_line_width(7)
        ctx.move_to(s * 40, 310); ctx.line_to(s * 40, 436); ctx.stroke()             # femur
        ctx.set_line_width(6)
        ctx.move_to(s * 39, 458); ctx.line_to(s * 41, 572); ctx.stroke()             # tibia
        ctx.set_line_width(3)
        ctx.move_to(s * 52, 462); ctx.line_to(s * 52, 568); ctx.stroke()             # fibula
        ctx.arc(s * 40, 446, 9, 0, 2 * math.pi); ctx.fill()                          # kneecap


def draw_front(ctx, t, breathe_amp=1.5):
    breathe = breathe_amp * math.sin(t * 2.2)
    draw_parts(ctx, front_parts(breathe))
    # soft inner highlight on the chest and face
    ctx.set_source(cairo.RadialGradient(-20, 170, 0, -20, 170, 90))
    ctx.get_source().add_color_stop_rgba(0, 1, 1, 1, 0.18); ctx.get_source().add_color_stop_rgba(1, 1, 1, 1, 0)
    ctx.arc(-20, 170, 90, 0, 2 * math.pi); ctx.fill()
    skeleton_front(ctx)
    # eyes (calm, simple) so it reads as a person, not a mannequin
    ctx.set_source_rgba(1, 1, 1, 0.75)
    for s in (1, -1):
        ctx.save(); ctx.translate(s * 11, 36); ctx.scale(1, 0.55); ctx.arc(0, 0, 4, 0, 2 * math.pi); ctx.restore(); ctx.fill()


# ------------------------------------------------------------------ side view, standing -> sitting
def side_pose(sit):
    """Joint positions (facing right) for sit = 0 (standing) .. 1 (sitting). Feet stay on the floor at y 640."""
    lerp = lambda a, b: a + (b - a) * sit
    hip = (lerp(560, 550), lerp(360, 452))
    knee = (lerp(566, 668), lerp(500, 462))
    ankle = (lerp(560, 668), 618)
    toe = (ankle[0] + 40, 636)
    lean = lerp(0, 14)
    shoulder = (hip[0] + 8 + lean, hip[1] - 168)
    neck_top = (shoulder[0] + 6, shoulder[1] - 26)
    head = (neck_top[0] + 6, neck_top[1] - 36)
    # standing: arm hangs; sitting: hand rests on the painful knee
    hand = (lerp(shoulder[0] + 10, knee[0] - 8), lerp(shoulder[1] + 160, knee[1] - 22))
    elbow = (lerp(shoulder[0] + 2, (shoulder[0] + hand[0]) / 2 - 6), lerp(shoulder[1] + 84, (shoulder[1] + hand[1]) / 2 + 22))
    return dict(hip=hip, knee=knee, ankle=ankle, toe=toe, shoulder=shoulder, neck_top=neck_top, head=head,
                hand=hand, elbow=elbow)


def side_parts(p):
    parts = []
    hip, sh = p["hip"], p["shoulder"]
    # torso: pelvis -> waist -> chest, a little wider at the chest; back slightly curved
    mid = ((hip[0] + sh[0]) / 2 - 4, (hip[1] + sh[1]) / 2)
    parts.append(limb_outline([hip, mid, (sh[0], sh[1] + 20)], [74, 60, 76], cap=0.35))
    parts.append(limb_outline([p["neck_top"], (sh[0] + 2, sh[1] + 4)], [24, 30], cap=0.2))
    hx, hy = p["head"]
    head = []
    for i in range(28):
        a = i * 2 * math.pi / 28
        r = 33
        x, y = hx + r * math.cos(a), hy + r * 1.1 * math.sin(a)
        if -0.6 < a - 0.1 < 0.5 or a > 2 * math.pi - 0.5:      # nose and chin on the face side (right)
            x += 4
        head.append((x, y))
    parts.append(head)
    # far leg (behind) is drawn by the caller with lower alpha; this is the near leg
    parts.append(limb_outline([hip, ((hip[0] + p["knee"][0]) / 2, (hip[1] + p["knee"][1]) / 2), p["knee"]], [64, 54, 40], cap=0.3))
    calf = ((p["knee"][0] + p["ankle"][0]) / 2 - 6, (p["knee"][1] + p["ankle"][1]) / 2)
    parts.append(limb_outline([p["knee"], calf, p["ankle"]], [40, 44, 22], cap=0.3))
    parts.append(limb_outline([(p["ankle"][0] - 6, p["ankle"][1] + 4), p["toe"]], [22, 14], cap=0.5))
    parts.append(limb_outline([(sh[0], sh[1] + 10), p["elbow"], p["hand"]], [30, 24, 20], cap=0.5))
    return parts


def draw_side(ctx, sit):
    p = side_pose(sit)
    draw_parts(ctx, side_parts(p))
    # bones of the near leg
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_source_rgba(1, 1, 1, 0.35)
    ctx.set_line_width(7)
    ctx.move_to(*p["hip"]); ctx.line_to(*p["knee"]); ctx.stroke()
    ctx.set_line_width(6)
    ctx.move_to(*p["knee"]); ctx.line_to(*p["ankle"]); ctx.stroke()
    hx, hy = p["head"]
    ctx.set_source_rgba(1, 1, 1, 0.75)
    ctx.save(); ctx.translate(hx + 16, hy - 4); ctx.scale(1, 0.55); ctx.arc(0, 0, 4, 0, 2 * math.pi); ctx.restore(); ctx.fill()
    return p
