"""10-second intro film for the Knee OA Grader app, drawn frame by frame with cairo.

Story: a humanoid -> zoom on the knee -> the knee glows red with pain -> he sits, holding it ->
inside the knee the cartilage cushion wears away (osteoarthritis) -> two doctors give two grades
(KL 2 and KL 4) -> "Here our model and app helps" -> the AI model -> the app.
"""
import math
import subprocess
import sys

import cairocffi as cairo
import numpy as np

import human

W, H, FPS = 1280, 720, 30
FONT = "Inter Display"
OUT = __import__("os").path.dirname(__import__("os").path.abspath(__file__)) + "/"


# ------------------------------------------------------------------ helpers
def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def seg(t, a, b):
    return clamp((t - a) / (b - a))


def ease(x):                          # ease in-out cubic
    x = clamp(x)
    return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


def ease_out(x):
    x = clamp(x)
    return 1 - (1 - x) ** 3


def back_out(x):                      # small overshoot
    x = clamp(x)
    c1, c3 = 1.70158, 2.70158
    return 1 + c3 * (x - 1) ** 3 + c1 * (x - 1) ** 2


def hexc(h, a=1.0):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)) + (a,)


def lin(x0, y0, x1, y1, stops):
    g = cairo.LinearGradient(x0, y0, x1, y1)
    for o, c in stops:
        g.add_color_stop_rgba(o, *c)
    return g


def rad(cx, cy, r, stops, r0=0):
    g = cairo.RadialGradient(cx, cy, r0, cx, cy, r)
    for o, c in stops:
        g.add_color_stop_rgba(o, *c)
    return g


def rrect(ctx, x, y, w, h, r):
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    ctx.close_path()


def text(ctx, s, x, y, size, colour=(1, 1, 1, 1), weight=cairo.FONT_WEIGHT_BOLD, align="left", source=None):
    ctx.select_font_face(FONT, cairo.FONT_SLANT_NORMAL, weight)
    ctx.set_font_size(size)
    ext = ctx.text_extents(s)
    if align == "center":
        x -= ext[4] / 2
    elif align == "right":
        x -= ext[4]
    ctx.move_to(x, y)
    if source is not None:
        ctx.set_source(source)
    else:
        ctx.set_source_rgba(*colour)
    ctx.show_text(s)
    return ext[4]


def load_png(path, max_w=None):
    import cv2
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if max_w and im.shape[1] > max_w:
        im = cv2.resize(im, (max_w, int(im.shape[0] * max_w / im.shape[1])), interpolation=cv2.INTER_AREA)
    h, w = im.shape[:2]
    bgra = np.dstack([im, np.full((h, w), 255, np.uint8)])
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
    stride = surf.get_stride()
    buf = np.ndarray((h, stride // 4, 4), np.uint8, buffer=surf.get_data())
    buf[:, :w] = bgra
    surf.mark_dirty()
    return surf


def draw_image(ctx, surf, x, y, w, h, radius=14, alpha=1.0):
    ctx.save()
    rrect(ctx, x, y, w, h, radius)
    ctx.clip()
    ctx.translate(x, y)
    ctx.scale(w / surf.get_width(), h / surf.get_height())
    ctx.set_source_surface(surf, 0, 0)
    ctx.paint_with_alpha(alpha)
    ctx.restore()


XRAY = load_png(OUT + "xray.png")
HEAT = load_png(OUT + "heat.png")
APP = load_png(OUT + "app.png", 1100)


# ------------------------------------------------------------------ background
def background(ctx, t, tone=0.0):
    """Deep navy-to-violet gradient with slow glowing orbs. tone 0 = blue, 1 = warmer violet."""
    ctx.set_source(lin(0, 0, W, H, [(0, hexc("#050b1f")), (0.55, hexc("#0b1f4d")),
                                    (1, hexc("#2a0f4f") if tone else hexc("#12205c"))]))
    ctx.paint()
    for cx, cy, r, c, sp in [(0.78, 0.22, 420, "#2f7bff", 0.6), (0.15, 0.85, 380, "#7b3dff", 0.45),
                             (0.5, 0.5, 300, "#00c2ff", 0.35)]:
        x = cx * W + 40 * math.sin(t * sp * 2)
        y = cy * H + 30 * math.cos(t * sp * 1.6)
        ctx.set_source(rad(x, y, r, [(0, hexc(c, 0.28)), (1, hexc(c, 0))]))
        ctx.paint()
    # fine grid
    ctx.set_line_width(1)
    ctx.set_source_rgba(1, 1, 1, 0.035)
    for gx in range(0, W, 40):
        ctx.move_to(gx + 0.5, 0); ctx.line_to(gx + 0.5, H)
    for gy in range(0, H, 40):
        ctx.move_to(0, gy + 0.5); ctx.line_to(W, gy + 0.5)
    ctx.stroke()


def caption(ctx, s, t, t0, t1, y=640, size=30):
    a = seg(t, t0, t0 + 0.25) * (1 - seg(t, t1 - 0.2, t1))
    if a <= 0:
        return
    dy = 16 * (1 - ease_out(seg(t, t0, t0 + 0.35)))
    ctx.select_font_face(FONT, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    ctx.set_font_size(size)
    wdt = ctx.text_extents(s)[4]
    rrect(ctx, W / 2 - wdt / 2 - 22, y - size - 4 + dy, wdt + 44, size + 26, (size + 26) / 2)
    ctx.set_source_rgba(0.02, 0.05, 0.14, 0.55 * a)
    ctx.fill()
    text(ctx, s, W / 2, y + dy, size, (1, 1, 1, a), align="center")


# ------------------------------------------------------------------ humanoid (front view)
BODY = lin(0, -40, 0, 600, [(0, hexc("#7fe3ff")), (0.5, hexc("#3b8dff")), (1, hexc("#6a4dff"))])
KNEE_R = human.FRONT_KNEE_R  # right knee (viewer's right) in body coordinates; top of head at y 0


def limb(ctx, pts, width, glow=True):
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    if glow:
        ctx.move_to(*pts[0])
        for p in pts[1:]:
            ctx.line_to(*p)
        ctx.set_source_rgba(0.35, 0.75, 1, 0.16)
        ctx.set_line_width(width + 16)
        ctx.stroke()
    ctx.move_to(*pts[0])
    for p in pts[1:]:
        ctx.line_to(*p)
    ctx.set_source(BODY)
    ctx.set_line_width(width)
    ctx.stroke()


def humanoid_front(ctx, t, knee_pain=0.0):
    """Stylised glass humanoid standing, ~620 px tall, origin at the middle of the hips' top."""
    breathe = 1.5 * math.sin(t * 3)
    # legs
    limb(ctx, [(-40, 300), (-40, 420), (-42, 548)], 44)
    limb(ctx, [(40, 300), (40, 420), (42, 548)], 44)
    limb(ctx, [(-42, 548), (-62, 560)], 26)
    limb(ctx, [(42, 548), (62, 560)], 26)
    # torso
    ctx.move_to(-78, 110 + breathe)
    ctx.curve_to(-92, 190, -70, 270, -62, 315)
    ctx.line_to(62, 315)
    ctx.curve_to(70, 270, 92, 190, 78, 110 + breathe)
    ctx.curve_to(40, 92, -40, 92, -78, 110 + breathe)
    ctx.close_path()
    ctx.set_source_rgba(0.35, 0.75, 1, 0.18)
    ctx.set_line_width(14)
    ctx.stroke_preserve()
    ctx.set_source(BODY)
    ctx.fill()
    # arms
    limb(ctx, [(-86, 120), (-104, 215), (-112, 305)], 30)
    limb(ctx, [(86, 120), (104, 215), (112, 305)], 30)
    # neck + head
    limb(ctx, [(0, 70), (0, 100)], 30, glow=False)
    ctx.arc(0, 30 + breathe * 0.5, 44, 0, 2 * math.pi)
    ctx.set_source_rgba(0.35, 0.75, 1, 0.2); ctx.set_line_width(14); ctx.stroke_preserve()
    ctx.set_source(BODY); ctx.fill()
    # inner light lines (a "scan body" look)
    ctx.set_source_rgba(1, 1, 1, 0.22); ctx.set_line_width(2)
    for y in range(130, 300, 28):
        ctx.move_to(-55, y); ctx.line_to(55, y)
    ctx.stroke()
    # visor
    rrect(ctx, -30, 18 + breathe * 0.5, 60, 18, 9)
    ctx.set_source(lin(-30, 0, 30, 0, [(0, hexc("#ffffff", 0.9)), (1, hexc("#bfe9ff", 0.6))]))
    ctx.fill()
    # knee joints
    for kx in (-40, 40):
        ctx.arc(kx, 420, 15, 0, 2 * math.pi)
        ctx.set_source_rgba(1, 1, 1, 0.55); ctx.fill()
    if knee_pain > 0:
        pain_glow(ctx, KNEE_R[0], KNEE_R[1], t, knee_pain, scale=1.0)


def pain_glow(ctx, x, y, t, amount, scale=1.0):
    pulse = 0.5 + 0.5 * math.sin(t * 14)
    r = (40 + 26 * pulse) * scale
    ctx.set_source(rad(x, y, r * 2.2, [(0, hexc("#ff2d55", 0.95 * amount)), (0.35, hexc("#ff3b30", 0.55 * amount)),
                                         (1, hexc("#ff3b30", 0))]))
    ctx.arc(x, y, r * 2.2, 0, 2 * math.pi)
    ctx.fill()
    ctx.arc(x, y, 16 * scale, 0, 2 * math.pi)
    ctx.set_source_rgba(1, 0.85, 0.85, amount)
    ctx.fill()
    # pain rays
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    for i in range(8):
        a = i * math.pi / 4 + t * 0.8
        r0, r1 = (34 + 10 * pulse) * scale, (58 + 22 * pulse) * scale
        ctx.move_to(x + r0 * math.cos(a), y + r0 * math.sin(a))
        ctx.line_to(x + r1 * math.cos(a), y + r1 * math.sin(a))
    ctx.set_source_rgba(1, 0.4, 0.45, 0.85 * amount)
    ctx.set_line_width(4 * scale)
    ctx.stroke()


def scene_body(ctx, t):
    """0 - 2.9 s: humanoid, zoom to the knee, the knee turns red and pulses."""
    background(ctx, t)
    # floor ring
    ctx.save()
    ctx.translate(W / 2, 660)
    ctx.scale(1, 0.22)
    for i, a in enumerate((0.25, 0.12)):
        ctx.arc(0, 0, 150 + 70 * i + 10 * math.sin(t * 3), 0, 2 * math.pi)
        ctx.set_source_rgba(0.3, 0.8, 1, a); ctx.set_line_width(6); ctx.stroke()
    ctx.restore()
    z = ease(seg(t, 0.55, 1.6))
    scale = 1.0 + 1.8 * z
    # camera: body origin at (W/2, 90) when z = 0; knee goes to the centre when z = 1
    fx, fy = KNEE_R
    cam_x = (1 - z) * (W / 2) + z * (W / 2 - fx * scale)
    cam_y = (1 - z) * 50 + z * (H / 2 - fy * scale)
    appear = ease_out(seg(t, 0.0, 0.45))
    ctx.save()
    ctx.translate(cam_x, cam_y + 30 * (1 - appear))
    ctx.scale(scale, scale)
    ctx.push_group()
    human.draw_front(ctx, t)
    kp = ease(seg(t, 1.6, 2.1))
    if kp > 0:
        pain_glow(ctx, KNEE_R[0], KNEE_R[1], t, kp, scale=0.8)
    ctx.pop_group_to_source()
    ctx.paint_with_alpha(appear)
    ctx.restore()
    # scan line on the body at the start
    if t < 1.0:
        sy = 60 + 600 * seg(t, 0.05, 0.9)
        ctx.set_source(lin(0, sy - 30, 0, sy + 4, [(0, hexc("#7fe3ff", 0)), (1, hexc("#7fe3ff", 0.55))]))
        ctx.rectangle(W / 2 - 220, sy - 30, 440, 34); ctx.fill()
    caption(ctx, "Meet Ravi.", t, 0.15, 1.3)
    caption(ctx, "One day, his knee starts to hurt.", t, 1.65, 2.95)


# ------------------------------------------------------------------ sitting, holding the knee (side view)
def scene_sit(ctx, t):
    """He sits down on a chair, holding the painful knee."""
    background(ctx, t, tone=0.5)
    lt = t - 2.9
    sit = ease(seg(lt, 0.0, 0.6))
    ctx.save()
    ctx.translate(20, 20)
    # chair (behind him)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_source(lin(0, 300, 0, 640, [(0, hexc("#9fb8ff", 0.75)), (1, hexc("#5b6cff", 0.55))]))
    ctx.set_line_width(12)
    ctx.move_to(470, 486); ctx.line_to(610, 486); ctx.stroke()
    ctx.move_to(482, 486); ctx.line_to(482, 640); ctx.stroke()
    ctx.move_to(600, 486); ctx.line_to(600, 640); ctx.stroke()
    ctx.move_to(470, 300); ctx.line_to(470, 486); ctx.stroke()
    p = human.draw_side(ctx, sit)
    pain_glow(ctx, p["knee"][0], p["knee"][1], t, 0.75 + 0.25 * sit, scale=0.85)
    a = seg(lt, 0.45, 0.65)
    if a:
        kx, ky = p["knee"]
        for dx, dy in [(64, -78), (92, -40), (52, -116)]:
            ctx.move_to(kx + dx, ky + dy); ctx.line_to(kx + dx + 26, ky + dy - 14)
        ctx.set_source_rgba(1, 0.5, 0.5, a); ctx.set_line_width(5); ctx.stroke()
    ctx.restore()
    caption(ctx, "Pain. Stiffness. Every step hurts.", t, 2.95, 4.25)


# ------------------------------------------------------------------ inside the knee
def bone(ctx, top=True, spur=0.0):
    """Femur (top) or tibia (bottom) in a simple cross-section, centred at x = 0."""
    ctx.new_path()
    if top:
        ctx.move_to(-95, -260)
        ctx.line_to(-90, -110)
        ctx.curve_to(-170, -70, -190, 10, -120, 25)        # outer condyle
        ctx.curve_to(-60, 40, -30, 0, 0, -4)
        ctx.curve_to(30, 0, 60, 40, 120, 25)
        ctx.curve_to(190, 10, 170, -70, 90, -110)
        ctx.line_to(95, -260)
        ctx.close_path()
    else:
        ctx.move_to(-190, 60)
        ctx.curve_to(-120, 48, -60, 52, 0, 56)
        ctx.curve_to(60, 52, 120, 48, 190, 60)
        ctx.curve_to(185, 110, 120, 140, 85, 160)
        ctx.line_to(80, 300)
        ctx.line_to(-80, 300)
        ctx.line_to(-85, 160)
        ctx.curve_to(-120, 140, -185, 110, -190, 60)
        ctx.close_path()
    ctx.set_source(lin(0, -260 if top else 60, 0, 30 if top else 300,
                       [(0, hexc("#f4f1e8")), (1, hexc("#d9cfb8"))]))
    ctx.fill_preserve()
    ctx.set_source_rgba(1, 1, 1, 0.5); ctx.set_line_width(3); ctx.stroke()
    if spur > 0:                                             # osteophytes (bone spurs) at the edges
        for sx in (-1, 1):
            ctx.move_to(sx * (175 if not top else 160), 55 if not top else 18)
            ctx.line_to(sx * (175 + 34 * spur if not top else 160 + 30 * spur), (55 if not top else 18) + (-18 if not top else 16) * spur)
            ctx.line_to(sx * (150 if not top else 140), 62 if not top else 26)
            ctx.close_path()
        ctx.set_source_rgba(0.92, 0.86, 0.7, 1); ctx.fill()


def scene_inside(ctx, t):
    """4.2 - 5.9 s: inside the knee, the cartilage cushion wears away."""
    background(ctx, t, tone=1.0)
    lt = t - 4.2
    zoom_in = ease_out(seg(lt, 0, 0.45))
    wear = ease(seg(lt, 0.45, 1.3))
    ctx.save()
    ctx.translate(W / 2 - 170, H / 2 - 10)
    s = 0.55 + 0.45 * zoom_in
    ctx.scale(s, s)
    ctx.push_group()
    gap = 30 - 22 * wear                                    # joint space narrows
    ctx.save(); ctx.translate(0, -gap / 2); bone(ctx, True, spur=wear); ctx.restore()
    ctx.save(); ctx.translate(0, gap / 2); bone(ctx, False, spur=wear); ctx.restore()
    # cartilage cushions (blue), thin out and crack
    th = 18 - 14 * wear
    for top in (True, False):
        y = (-gap / 2 + 4) if top else (gap / 2 + 52)
        ctx.new_path()
        ctx.move_to(-150, y); ctx.curve_to(-70, y + (10 if top else -6), 70, y + (10 if top else -6), 150, y)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_source(lin(-150, 0, 150, 0, [(0, hexc("#36d1ff", 0.95)), (1, hexc("#4f7dff", 0.95))]))
        ctx.set_line_width(th)
        if wear > 0.6:
            ctx.set_dash([60, 18 + 30 * wear], 0)
        ctx.stroke()
        ctx.set_dash([], 0)
    # friction sparks where bone meets bone
    if wear > 0.55:
        for i in range(10):
            a = (i / 10) * 2 * math.pi + t * 6
            r = 20 + 30 * ((i * 37 % 10) / 10) * (0.5 + 0.5 * math.sin(t * 20 + i))
            x, y = (-60 if i % 2 else 60) + r * math.cos(a), 30 + r * math.sin(a) * 0.5
            ctx.arc(x, y, 3 + 2 * (i % 3), 0, 2 * math.pi)
            ctx.set_source_rgba(1, 0.35 + 0.3 * (i % 2), 0.2, 0.9 * seg(wear, 0.55, 0.8))
            ctx.fill()
        pain_glow(ctx, 0, 30, t, 0.6 * seg(wear, 0.55, 1.0), scale=1.6)
    ctx.pop_group_to_source()
    ctx.paint_with_alpha(zoom_in)
    ctx.restore()
    # what each part is
    la = seg(lt, 0.25, 0.5) * zoom_in
    if la > 0:
        bx, by = W / 2 - 170, H / 2 - 10
        for label, (lx, ly), (px, py), col in [("Femur (thigh bone)", (40, 150), (bx - 60, by - 150), "#e8f4ff"),
                                                ("Cartilage cushion", (40, 330), (bx - 120, by + 6), "#7fe3ff"),
                                                ("Tibia (shin bone)", (40, 520), (bx - 50, by + 190), "#e8f4ff")]:
            ctx.set_source_rgba(*hexc(col, 0.7 * la)); ctx.set_line_width(2)
            ctx.move_to(lx + 190, ly - 8); ctx.line_to(px, py); ctx.stroke()
            ctx.arc(px, py, 4, 0, 2 * math.pi); ctx.fill()
            text(ctx, label, lx, ly, 20, hexc(col, la))
    # labels on the right
    x0 = 720
    a1 = seg(lt, 0.2, 0.45)
    text(ctx, "INSIDE THE KNEE", x0, 230, 18, (0.55, 0.85, 1, a1))
    text(ctx, "Cartilage cushion", x0, 280, 40, (1, 1, 1, a1))
    a2 = seg(lt, 0.7, 0.95)
    text(ctx, "wears away", x0, 330, 40, source=lin(x0, 0, x0 + 260, 0, [(0, hexc("#ff7a59", a2)), (1, hexc("#ff2d78", a2))]))
    a3 = seg(lt, 1.05, 1.3)
    text(ctx, "Bone rubs on bone, spurs grow:", x0, 390, 24, (0.85, 0.9, 1, a3), weight=cairo.FONT_WEIGHT_NORMAL)
    text(ctx, "Osteoarthritis", x0, 440, 44, source=lin(x0, 0, x0 + 330, 0, [(0, hexc("#ffd166", a3)), (1, hexc("#ff5a5f", a3))]))


# ------------------------------------------------------------------ two doctors, two grades
def doctor(ctx, x, y, s=1.0, tint="#3b8dff"):
    ctx.save(); ctx.translate(x, y); ctx.scale(s, s)
    ctx.arc(0, 0, 30, 0, 2 * math.pi); ctx.set_source(lin(0, -30, 0, 30, [(0, hexc("#ffe0c7")), (1, hexc("#f1b98e"))])); ctx.fill()
    ctx.arc(0, -8, 31, math.pi, 2 * math.pi); ctx.set_source_rgba(*hexc("#2b2140")); ctx.fill()
    ctx.move_to(-58, 110); ctx.curve_to(-58, 50, -40, 38, 0, 38); ctx.curve_to(40, 38, 58, 50, 58, 110); ctx.close_path()
    ctx.set_source(lin(0, 38, 0, 110, [(0, hexc("#ffffff")), (1, hexc("#dfe8ff"))])); ctx.fill()
    ctx.move_to(0, 40); ctx.line_to(-10, 110); ctx.line_to(10, 110); ctx.close_path(); ctx.set_source_rgba(*hexc(tint)); ctx.fill()
    ctx.set_line_width(4); ctx.set_source_rgba(*hexc("#30475e"))
    ctx.move_to(-20, 44); ctx.curve_to(-30, 80, 0, 92, 8, 72); ctx.stroke()
    ctx.arc(10, 70, 5, 0, 2 * math.pi); ctx.fill()
    ctx.restore()


def report_card(ctx, x, y, t, t0, name, grade, colour):
    a = ease_out(seg(t, t0, t0 + 0.3))
    if a <= 0:
        return
    ctx.save(); ctx.translate(x, y + 40 * (1 - a))
    rrect(ctx, -170, -150, 340, 330, 26)
    ctx.set_source_rgba(1, 1, 1, 0.09 * a); ctx.fill_preserve()
    ctx.set_source_rgba(1, 1, 1, 0.22 * a); ctx.set_line_width(2); ctx.stroke()
    ctx.push_group()
    doctor(ctx, -95, -70, 0.8, colour)
    text(ctx, name, -40, -88, 22, (1, 1, 1, 1))
    text(ctx, "Same knee X-ray", -40, -60, 16, (0.75, 0.85, 1, 1), weight=cairo.FONT_WEIGHT_NORMAL)
    # report sheet
    rrect(ctx, -140, 0, 280, 150, 14); ctx.set_source_rgba(0.97, 0.98, 1, 0.96); ctx.fill()
    text(ctx, "REPORT", -118, 30, 15, (0.35, 0.42, 0.55, 1))
    ctx.set_source_rgba(0.75, 0.8, 0.88, 1)
    for i in range(3):
        rrect(ctx, -118, 46 + 18 * i, 120 - 22 * i, 7, 3.5); ctx.fill()
    ctx.pop_group_to_source(); ctx.paint_with_alpha(a)
    # stamp with a bounce
    st = back_out(seg(t, t0 + 0.35, t0 + 0.65))
    if st > 0.02:
        ctx.save(); ctx.translate(72, 80); ctx.rotate(-0.18); ctx.scale(st, st)
        rrect(ctx, -62, -40, 124, 80, 16)
        ctx.set_source(lin(-62, 0, 62, 0, [(0, hexc(colour)), (1, hexc(colour, 0.8))])); ctx.fill()
        text(ctx, grade, 0, 16, 44, (1, 1, 1, 1), align="center")
        ctx.restore()
    ctx.restore()


def scene_doctors(ctx, t):
    """5.9 - 7.6 s: two doctors read the same X-ray: KL 2 and KL 4."""
    background(ctx, t)
    a = seg(t, 5.9, 6.15)
    text(ctx, "Two doctors. One X-ray.", W / 2, 120, 44, (1, 1, 1, a), align="center")
    report_card(ctx, W / 2 - 230, 370, t, 6.0, "Doctor A", "KL 2", "#f59e0b")
    report_card(ctx, W / 2 + 230, 370, t, 6.35, "Doctor B", "KL 4", "#ef4444")
    q = back_out(seg(t, 6.95, 7.2))
    if q > 0.02:
        pulse = 1 + 0.06 * math.sin(t * 10)
        ctx.save(); ctx.translate(W / 2, 380); ctx.scale(q * pulse, q * pulse)
        ctx.arc(0, 0, 46, 0, 2 * math.pi)
        ctx.set_source(lin(-46, -46, 46, 46, [(0, hexc("#a855f7")), (1, hexc("#ec4899"))])); ctx.fill()
        text(ctx, "?", 0, 20, 56, (1, 1, 1, 1), align="center")
        ctx.restore()
    caption(ctx, "Different grades mean different treatment.", t, 6.95, 7.7, y=660, size=28)


# ------------------------------------------------------------------ "Here our model & app helps"
def scene_headline(ctx, t):
    """7.6 - 8.9 s: big streaming text."""
    lt = t - 7.6
    ctx.set_source(lin(0, 0, W, H, [(0, hexc("#0a1a4a")), (0.5, hexc("#3b1d8f")), (1, hexc("#0b5cff"))]))
    ctx.paint()
    ctx.set_source(rad(W * 0.5 + 200 * math.sin(t), H * 0.5, 520, [(0, hexc("#00d4ff", 0.35)), (1, hexc("#00d4ff", 0))]))
    ctx.paint()
    lines = ["Here our model", "& app helps"]
    total = sum(len(l) for l in lines)
    shown = int(total * ease_out(seg(lt, 0.05, 0.85)) + 0.999)
    grad = lin(W / 2 - 420, 0, W / 2 + 420, 0, [(0, hexc("#7fe3ff")), (0.5, hexc("#ffffff")), (1, hexc("#ff9ad5"))])
    n = 0
    for i, l in enumerate(lines):
        part = l[:max(0, min(len(l), shown - n))]
        n += len(l)
        ctx.select_font_face(FONT, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
        ctx.set_font_size(96)
        full_w = ctx.text_extents(l)[4]
        x = W / 2 - full_w / 2
        y = 330 + i * 118
        text(ctx, part, x, y, 96, source=grad)
        if 0 < len(part) < len(l) or (i == 1 and len(part) == len(l) and int(t * 4) % 2 == 0):
            cw = ctx.text_extents(part)[4] if part else 0
            ctx.rectangle(x + cw + 6, y - 80, 8, 92); ctx.set_source_rgba(1, 1, 1, 0.9); ctx.fill()
    sw = ease(seg(lt, 0.8, 1.2))
    if sw > 0:
        ctx.set_source(lin(0, 0, W, 0, [(0, hexc("#7fe3ff", 0)), (0.5, hexc("#ffffff", 0.9)), (1, hexc("#ff9ad5", 0))]))
        rrect(ctx, W / 2 - 300 * sw, 500, 600 * sw, 6, 3); ctx.fill()


# ------------------------------------------------------------------ the model
def slab(ctx, x, y, w, h, d, c1, c2, a):
    ctx.move_to(x, y); ctx.line_to(x + d, y - d * 0.6); ctx.line_to(x + d + w, y - d * 0.6); ctx.line_to(x + w, y); ctx.close_path()
    ctx.set_source_rgba(*hexc(c2, 0.85 * a)); ctx.fill()
    ctx.move_to(x + w, y); ctx.line_to(x + w + d, y - d * 0.6); ctx.line_to(x + w + d, y + h - d * 0.6); ctx.line_to(x + w, y + h); ctx.close_path()
    ctx.set_source_rgba(*hexc(c1, 0.7 * a)); ctx.fill()
    rrect(ctx, x, y, w, h, 4)
    ctx.set_source(lin(x, y, x, y + h, [(0, hexc(c1, a)), (1, hexc(c2, a))])); ctx.fill()


def scene_model(ctx, t):
    """8.9 - 9.9 s: X-ray -> DenseNet121 -> KL 4 with Grad-CAM."""
    lt = t - 8.9
    background(ctx, t)
    text(ctx, "OUR AI MODEL", 80, 110, 18, (0.55, 0.85, 1, seg(lt, 0, 0.15)))
    text(ctx, "DenseNet121 + Grad-CAM", 80, 160, 46, (1, 1, 1, seg(lt, 0, 0.2)))
    a = ease_out(seg(lt, 0.0, 0.25))
    draw_image(ctx, XRAY, 80, 230, 280, 280, 18, a)
    sy = 230 + 280 * ((lt * 1.6) % 1)
    ctx.set_source(lin(0, sy - 24, 0, sy, [(0, hexc("#7fe3ff", 0)), (1, hexc("#7fe3ff", 0.7 * a))]))
    ctx.rectangle(80, sy - 24, 280, 24); ctx.fill()
    for i, (w, h, c1, c2) in enumerate([(26, 230, "#38bdf8", "#2563eb"), (26, 190, "#60a5fa", "#4f46e5"),
                                        (26, 150, "#818cf8", "#7c3aed"), (26, 110, "#a78bfa", "#c026d3")]):
        sa = ease_out(seg(lt, 0.12 + i * 0.08, 0.3 + i * 0.08))
        slab(ctx, 420 + i * 70, 370 - h / 2 + 10, w, h, 22, c1, c2, sa)
    # flowing dots
    for i in range(6):
        p = ((lt * 1.4) + i / 6) % 1
        x = 370 + p * 340
        ctx.arc(x, 380 + 8 * math.sin(p * 6.28), 5, 0, 2 * math.pi)
        ctx.set_source_rgba(0.5, 0.9, 1, 0.9 * seg(lt, 0.3, 0.45)); ctx.fill()
    oa = back_out(seg(lt, 0.45, 0.75))
    if oa > 0.02:
        ctx.save(); ctx.translate(960, 370); ctx.scale(oa, oa)
        rrect(ctx, -170, -150, 340, 300, 26)
        ctx.set_source_rgba(1, 1, 1, 0.1); ctx.fill_preserve(); ctx.set_source_rgba(1, 1, 1, 0.25); ctx.set_line_width(2); ctx.stroke()
        draw_image(ctx, HEAT, -150, -130, 130, 130, 14)
        rrect(ctx, 0, -128, 130, 70, 18); ctx.set_source(lin(0, 0, 130, 0, [(0, hexc("#ef4444")), (1, hexc("#f97316"))])); ctx.fill()
        text(ctx, "KL 4", 65, -80, 40, (1, 1, 1, 1), align="center")
        text(ctx, "Severe osteoarthritis", -150, 40, 24, (1, 1, 1, 1))
        text(ctx, "Confidence 95.6%", -150, 76, 20, (0.75, 0.88, 1, 1), weight=cairo.FONT_WEIGHT_NORMAL)
        rrect(ctx, -150, 96, 300, 12, 6); ctx.set_source_rgba(1, 1, 1, 0.15); ctx.fill()
        rrect(ctx, -150, 96, 300 * 0.956 * ease(seg(lt, 0.6, 0.95)), 12, 6)
        ctx.set_source(lin(-150, 0, 150, 0, [(0, hexc("#22d3ee")), (1, hexc("#a855f7"))])); ctx.fill()
        ctx.restore()


# ------------------------------------------------------------------ the app
def scene_app(ctx, t):
    """9.9 - 11.0 s: the app slides in; fades to the app's blue at the end."""
    lt = t - 9.9
    ctx.set_source(lin(0, 0, W, H, [(0, hexc("#071430")), (0.6, hexc("#123a8c")), (1, hexc("#3b1d8f"))]))
    ctx.paint()
    ctx.set_source(rad(W / 2, H / 2 + 80, 600, [(0, hexc("#338ced", 0.45)), (1, hexc("#338ced", 0))])); ctx.paint()
    a = ease_out(seg(lt, 0.0, 0.4))
    text(ctx, "Knee OA Grader", W / 2, 92, 52, source=lin(W / 2 - 230, 0, W / 2 + 230, 0, [(0, hexc("#7fe3ff", a)), (1, hexc("#ffffff", a))]), align="center")
    text(ctx, "Grade  ·  Explain  ·  Guide", W / 2, 132, 22, (0.8, 0.88, 1, a), weight=cairo.FONT_WEIGHT_NORMAL, align="center")
    # laptop frame
    s = 0.9 + 0.1 * ease_out(seg(lt, 0, 0.5))
    ctx.save(); ctx.translate(W / 2, 430 + 80 * (1 - a)); ctx.scale(s, s)
    fw, fh = 860, 470
    rrect(ctx, -fw / 2 - 16, -fh / 2 - 16, fw + 32, fh + 32, 22)
    ctx.set_source(lin(0, -fh / 2, 0, fh / 2, [(0, hexc("#1f2937")), (1, hexc("#0b1220"))])); ctx.fill()
    ih = fw * APP.get_height() / APP.get_width()
    ctx.save(); rrect(ctx, -fw / 2, -fh / 2, fw, fh, 10); ctx.clip()
    draw_image(ctx, APP, -fw / 2, -fh / 2, fw, ih, 0, a)
    ctx.restore()
    ctx.move_to(-fw / 2 - 70, fh / 2 + 16); ctx.line_to(fw / 2 + 70, fh / 2 + 16)
    ctx.line_to(fw / 2 + 30, fh / 2 + 40); ctx.line_to(-fw / 2 - 30, fh / 2 + 40); ctx.close_path()
    ctx.set_source(lin(0, fh / 2, 0, fh / 2 + 40, [(0, hexc("#9aa4b2")), (1, hexc("#5b6472"))])); ctx.fill()
    ctx.restore()
    # shine sweep across the screen
    sx = -300 + 1900 * seg(lt, 0.35, 0.9)
    ctx.set_source(lin(sx - 120, 0, sx + 120, 0, [(0, (1, 1, 1, 0)), (0.5, (1, 1, 1, 0.18)), (1, (1, 1, 1, 0))]))
    ctx.paint()
    end = seg(lt, 0.8, 1.1)
    if end > 0:
        ctx.set_source_rgba(0.03, 0.08, 0.2, end); ctx.paint()


# ------------------------------------------------------------------ timeline with transitions
SCENES = [(0.0, 2.9, scene_body), (2.9, 4.2, scene_sit), (4.2, 5.9, scene_inside), (5.9, 7.6, scene_doctors),
          (7.6, 8.9, scene_headline), (8.9, 9.9, scene_model), (9.9, 11.0, scene_app)]
TRANS = {1: ("fade", 0.25), 2: ("zoom", 0.3), 3: ("fade", 0.25), 4: ("swipe", 0.3), 5: ("swipe", 0.3), 6: ("swipe", 0.3)}
DURATION = 11.0
SLOW = 1.8          # the whole film plays 1.8x slower than the story times above


def frame(ctx, t):
    for i, (a, b, fn) in enumerate(SCENES):
        if a <= t < b or (i == len(SCENES) - 1 and t >= a):
            kind, d = TRANS.get(i, ("fade", 0))
            p = ease(seg(t, a, a + d)) if d else 1.0
            if p < 1 and i > 0:
                prev = SCENES[i - 1][2]
                ctx.save()
                if kind == "swipe":
                    ctx.translate(-W * p, 0); prev(ctx, t)
                    ctx.restore(); ctx.save(); ctx.translate(W * (1 - p), 0); fn(ctx, t); ctx.restore()
                    # glowing seam
                    x = W * (1 - p)
                    ctx.set_source(lin(x - 40, 0, x + 6, 0, [(0, hexc("#7fe3ff", 0)), (1, hexc("#7fe3ff", 0.8))]))
                    ctx.rectangle(x - 40, 0, 46, H); ctx.fill()
                    return
                prev(ctx, t)
                ctx.restore()
                ctx.push_group()
                if kind == "zoom":
                    ctx.translate(W / 2, H / 2); ctx.scale(0.8 + 0.2 * p, 0.8 + 0.2 * p); ctx.translate(-W / 2, -H / 2)
                fn(ctx, t)
                ctx.pop_group_to_source()
                ctx.paint_with_alpha(p)
            else:
                fn(ctx, t)
            return


def render(start, end, path):
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    ctx = cairo.Context(surf)
    tmp = path.replace(".mp4", ".part.mp4")
    p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{W}x{H}",
                          "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                          "-pix_fmt", "yuv420p", "-movflags", "+faststart", tmp], stdin=subprocess.PIPE)
    n0, n1 = int(round(start * SLOW * FPS)), int(round(end * SLOW * FPS))
    for n in range(n0, n1):
        ctx.set_operator(cairo.OPERATOR_SOURCE); ctx.set_source_rgba(0, 0, 0, 1); ctx.paint()
        ctx.set_operator(cairo.OPERATOR_OVER)
        frame(ctx, n / FPS / SLOW)
        surf.flush()
        p.stdin.write(bytes(surf.get_data()))
    p.stdin.close()
    if p.wait() == 0:
        import os
        os.replace(tmp, path)


def still(t, path):
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    ctx = cairo.Context(surf)
    frame(ctx, t)
    surf.write_to_png(path)


if __name__ == "__main__":
    if sys.argv[1] == "stills":
        for t in map(float, sys.argv[2:]):
            still(t, f"{OUT}still_{t:05.2f}.png")
    else:
        i = int(sys.argv[2])
        a, b, _ = SCENES[i]
        render(a, b if i < len(SCENES) - 1 else DURATION, f"{OUT}scene{i}.mp4")
