"""Intro film v4.

0 - 3.4 s      opening card "Let us understand the problem first" (voice)
3.4 - 9.4      Gemini clip 0-6 s at normal speed: Ravi's knee hurts, inside the knee
9.4 - 18.0     the two doctors, a little slower (0.6x) with gentle camera framing:
               Doctor A close-up "One doctor says grade two, a mild problem."   -> KL 2 · MILD badge
               Doctor B close-up "Another says grade four, a severe problem."   -> KL 4 · SEVERE badge
               push-in on Ravi "Same X-ray. Two different answers."             -> both results side by side
18.0 - 19.8    Gemini AI scene (0.9x)
19.8 - end     "Here our model steps in" streams in with the voice, then the X-ray is scanned
               "It scans the X-ray, and gives one confident grade." -> KL 4 · 95.6% confident
               "Let's explore. Swipe up."
"""
import math
import os
import subprocess
import sys

import cairocffi as cairo
import cv2
import numpy as np
import soundfile as sf

sys.path.insert(0, "/home/claude/intro")
import render as R

W, H, FPS = 1280, 720, 24
D = "/home/claude/film2/"
VOICE = "am_michael"
PRE = 3.4

# ---------------------------------------------------------------- the clip's timeline (G = time after the opening card)
# (G start, G end, kind, params)
#   play: source time runs from s0 at the given speed; frame = (scale, centre x, centre y) at start -> end
SHOTS = [
    (0.0, 6.0, "play", dict(s0=0.0, speed=1.0, f0=(1, 640, 360), f1=(1, 640, 360))),
    (6.0, 9.2, "play", dict(s0=6.0, speed=0.6, f0=(1.45, 330, 360), f1=(1.55, 320, 360))),     # Doctor A
    (9.2, 12.35, "play", dict(s0=6.0, speed=0.6, f0=(1.45, 950, 360), f1=(1.55, 960, 360))),   # Doctor B
    (12.35, 14.6, "play", dict(s0=7.55, speed=0.12, f0=(1.2, 640, 340), f1=(1.65, 640, 300))),  # push-in on Ravi
    (14.6, 16.4, "play", dict(s0=8.35, speed=0.9, f0=(1, 640, 360), f1=(1.04, 640, 360))),      # AI scene
]
FADES = [(14.6, 0.45)]            # crossfade into the AI scene
END0 = 16.4                       # our ending starts (G)
DUR_G = 29.0
DUR = PRE + DUR_G

VO = [("l0", -PRE + 0.35), ("l1", 0.15), ("l2", 3.2), ("d1", 5.95), ("d2", 9.3), ("d3", 12.4),
      ("conf", 14.65), ("ai", 16.75), ("l4", 18.5), ("l5", 22.3)]
CAPS = [("This is Ravi.", 0.15, 1.25), ("His knee hurts, every single day.", 1.45, 3.4),
        ("Inside, the cartilage cushion wears away.", 3.25, 5.8),
        ("One doctor says grade two, a mild problem.", 6.0, 9.15),
        ("Another says grade four, a severe problem.", 9.35, 12.15),
        ("Same X-ray. Two different answers.", 12.45, 14.6),
        ("We often get confused.", 14.7, 16.4)]
KL2_AT, MILD_AT = 5.95 + 1.25, 5.95 + 2.1
KL4_AT, SEVERE_AT = 9.3 + 0.95, 9.3 + 1.74


def load_frames():
    cap = cv2.VideoCapture(D + "gemini.mp4")
    fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(f)
    return fr


FR = load_frames()


def src_frame(s):
    """Frame at source time s, blended between neighbours so slowed parts stay smooth."""
    x = clamp_idx(s * FPS)
    i = int(x); a = x - i
    if a < 0.02 or i + 1 >= len(FR):
        return FR[i]
    return cv2.addWeighted(FR[i], 1 - a, FR[i + 1], a, 0)


def clamp_idx(x):
    return max(0.0, min(len(FR) - 1.0, x))


def framed(img, frame):
    """Camera framing: scale around a centre point (stays inside the picture)."""
    sc, cx, cy = frame
    if sc <= 1.001:
        return img
    w, h = W / sc, H / sc
    x0 = min(max(cx - w / 2, 0), W - w); y0 = min(max(cy - h / 2, 0), H - h)
    M = np.array([[sc, 0, -x0 * sc], [0, sc, -y0 * sc]], np.float32)
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR)


def to_point(frame, x, y):
    sc, cx, cy = frame
    if sc <= 1.001:
        return x, y
    w, h = W / sc, H / sc
    x0 = min(max(cx - w / 2, 0), W - w); y0 = min(max(cy - h / 2, 0), H - h)
    return (x - x0) * sc, (y - y0) * sc


def shot_image(g):
    for g0, g1, kind, p in SHOTS:
        if g0 <= g < g1 or (g >= g1 and (g0, g1) == SHOTS[-1][:2]):
            u = R.ease(R.seg(g, g0, g1))
            frame = tuple(a + (b - a) * u for a, b in zip(p["f0"], p["f1"]))
            img = framed(src_frame(p["s0"] + (g - g0) * p["speed"]), frame)
            return img, frame, (g0, g1)
    return FR[-1], (1, 640, 360), (0, 0)


def to_surface(bgr):
    h, w = bgr.shape[:2]
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
    buf = np.ndarray((h, surf.get_stride() // 4, 4), np.uint8, buffer=surf.get_data())
    buf[:, :w, :3] = bgr; buf[:, :w, 3] = 255
    surf.mark_dirty()
    return surf


# ---------------------------------------------------------------- overlays
def caption(ctx, g):
    for s, a, b in CAPS:
        if a <= g < b + 0.2:
            al = R.seg(g, a, a + 0.15) * (1 - R.seg(g, b, b + 0.2))
            ctx.select_font_face(R.FONT, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
            ctx.set_font_size(30)
            w = ctx.text_extents(s)[4]
            R.rrect(ctx, W / 2 - w / 2 - 22, 636, w + 44, 52, 26)
            ctx.set_source_rgba(0.02, 0.04, 0.12, 0.62 * al); ctx.fill()
            R.text(ctx, s, W / 2, 672, 30, (1, 1, 1, al), align="center")


def badge(ctx, x, y, grade, word, colour, g, t_grade, t_word, scale=1.0, alpha=1.0):
    s = R.back_out(R.seg(g, t_grade, t_grade + 0.35)) * scale
    if s < 0.02 or alpha <= 0:
        return
    ctx.save(); ctx.translate(x, y); ctx.rotate(-0.1); ctx.scale(s, s)
    ctx.push_group()
    R.rrect(ctx, -86, -48, 172, 96, 20)
    ctx.set_source(R.lin(-86, 0, 86, 0, [(0, R.hexc(colour)), (1, R.hexc(colour, 0.85))])); ctx.fill_preserve()
    ctx.set_source_rgba(1, 1, 1, 0.9); ctx.set_line_width(3); ctx.stroke()
    R.text(ctx, grade, 0, 6, 46, (1, 1, 1, 1), align="center")
    wa = R.ease_out(R.seg(g, t_word, t_word + 0.3))
    if wa > 0:
        R.text(ctx, word, 0, 36, 20, (1, 1, 1, wa), align="center")
    ctx.pop_group_to_source(); ctx.paint_with_alpha(alpha)
    ctx.restore()


def doctor_overlays(ctx, g, frame):
    if 6.0 <= g < 9.2:                                           # Doctor A close-up
        x, y = to_point(frame, 250, 470)
        badge(ctx, x, y, "KL 2", "MILD", "#f59e0b", g, KL2_AT, MILD_AT)
    elif 9.2 <= g < 12.35:                                       # Doctor B close-up
        x, y = to_point(frame, 1080, 470)
        badge(ctx, x, y, "KL 4", "SEVERE", "#ef4444", g, KL4_AT, SEVERE_AT)
    elif 12.35 <= g < 14.9:                                      # both answers beside Ravi
        a = R.ease_out(R.seg(g, 12.35, 12.7)) * (1 - R.ease(R.seg(g, 14.55, 14.9)))
        badge(ctx, 200, 230, "KL 2", "MILD", "#f59e0b", g, 12.35, 12.35, 0.9, a)
        badge(ctx, 1080, 230, "KL 4", "SEVERE", "#ef4444", g, 12.5, 12.5, 0.9, a)
        if a > 0:
            R.text(ctx, "Doctor A", 200, 160, 20, (1, 1, 1, 0.9 * a), align="center")
            R.text(ctx, "Doctor B", 1080, 160, 20, (1, 1, 1, 0.9 * a), align="center")


# ---------------------------------------------------------------- the ending
def typed(ctx, lines, g, t0, t1, size, y0, gap, grad, cursor_until):
    total = sum(len(l) for l in lines)
    shown = int(total * R.seg(g, t0, t1) + 0.999)
    n = 0
    for i, l in enumerate(lines):
        part = l[:max(0, min(len(l), shown - n))]
        n += len(l)
        ctx.select_font_face(R.FONT, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
        ctx.set_font_size(size)
        fw = ctx.text_extents(l)[4]
        x, y = W / 2 - fw / 2, y0 + i * gap
        R.text(ctx, part, x, y, size, source=grad)
        if (0 < len(part) < len(l)) or (i == len(lines) - 1 and len(part) == len(l) and g < cursor_until and int(g * 4) % 2 == 0):
            cw = ctx.text_extents(part)[4] if part else 0
            ctx.rectangle(x + cw + 6, y - size * 0.82, 7, size * 0.95); ctx.set_source_rgba(1, 1, 1, 0.9); ctx.fill()


def ending(ctx, g, last):
    R.background(ctx, g)
    ctx.set_source(R.rad(W * 0.5 + 160 * math.sin(g * 0.7), H * 0.45, 560, [(0, R.hexc("#3b82f6", 0.28)), (1, R.hexc("#3b82f6", 0))]))
    ctx.paint()
    fade = 1 - R.ease(R.seg(g, END0, END0 + 0.7))
    if fade > 0:
        ctx.save(); z = 1 + 0.06 * (1 - fade)
        ctx.translate(W / 2, H / 2); ctx.scale(z, z); ctx.translate(-W / 2, -H / 2)
        ctx.set_source_surface(last, 0, 0); ctx.paint_with_alpha(fade); ctx.restore()
    grad = R.lin(W / 2 - 430, 0, W / 2 + 430, 0, [(0, R.hexc("#7fe3ff")), (0.5, R.hexc("#ffffff")), (1, R.hexc("#ff9ad5"))])
    out = 1 - R.ease(R.seg(g, 21.95, 22.3))
    if out > 0:
        ctx.push_group()
        rise = 70 * R.ease(R.seg(g, 18.3, 18.9))                    # the headline moves up to make room
        typed(ctx, ["Here, our model", "steps in"], g, 16.85, 18.25, 86, 300 - rise, 100, grad, 18.6)
        # scanning strip: X-ray -> scan -> confident grade
        sa = R.ease_out(R.seg(g, 18.5, 18.9))
        if sa > 0:
            y = 430
            R.draw_image(ctx, R.XRAY, 330, y, 170, 170, 16, sa)
            sy = y + 170 * ((g - 18.5) * 0.9 % 1) if g < 20.3 else y + 170
            if g < 20.3:
                ctx.set_source(R.lin(0, sy - 22, 0, sy, [(0, R.hexc("#7fe3ff", 0)), (1, R.hexc("#7fe3ff", 0.8 * sa))]))
                ctx.rectangle(330, sy - 22, 170, 22); ctx.fill()
            R.text(ctx, "Scans the X-ray", 415, y + 204, 20, (0.85, 0.92, 1, sa), weight=cairo.FONT_WEIGHT_NORMAL, align="center")
            for i in range(5):                                       # flowing dots
                p = ((g - 18.5) * 1.3 + i / 5) % 1
                ctx.arc(530 + p * 200, y + 85 + 6 * math.sin(p * 6.28), 5, 0, 2 * math.pi)
                ctx.set_source_rgba(0.5, 0.9, 1, 0.85 * sa); ctx.fill()
            ra = R.back_out(R.seg(g, 20.2, 20.55))
            if ra > 0.02:
                ctx.save(); ctx.translate(865, y + 85); ctx.scale(ra, ra)
                R.rrect(ctx, -120, -85, 240, 170, 22)
                ctx.set_source_rgba(1, 1, 1, 0.1); ctx.fill_preserve(); ctx.set_source_rgba(1, 1, 1, 0.3); ctx.set_line_width(2); ctx.stroke()
                R.rrect(ctx, -100, -66, 200, 70, 18)
                ctx.set_source(R.lin(-100, 0, 100, 0, [(0, R.hexc("#ef4444")), (1, R.hexc("#f97316"))])); ctx.fill()
                R.text(ctx, "KL 4", 0, -17, 44, (1, 1, 1, 1), align="center")
                R.text(ctx, "95.6% confident", 0, 36, 22, (1, 1, 1, 1), align="center")
                R.rrect(ctx, -100, 52, 200, 10, 5); ctx.set_source_rgba(1, 1, 1, 0.15); ctx.fill()
                R.rrect(ctx, -100, 52, 200 * 0.956 * R.ease(R.seg(g, 20.4, 21.1)), 10, 5)
                ctx.set_source(R.lin(-100, 0, 100, 0, [(0, R.hexc("#22d3ee")), (1, R.hexc("#a855f7"))])); ctx.fill()
                ctx.restore()
                R.text(ctx, "One confident grade", 865, y + 204, 20, (0.85, 0.92, 1, min(1, ra)), weight=cairo.FONT_WEIGHT_NORMAL, align="center")
        ctx.pop_group_to_source(); ctx.paint_with_alpha(out)
    # Let's explore my project + swipe up (paced with the voice)
    a2 = R.ease_out(R.seg(g, 22.2, 22.5))
    if a2 > 0:
        g2 = R.lin(W / 2 - 380, 0, W / 2 + 380, 0, [(0, R.hexc("#7fe3ff")), (0.5, R.hexc("#ffffff")), (1, R.hexc("#c4b5fd"))])
        typed(ctx, ["Let's explore", "my project"], g, 22.4, 23.9, 92, 205, 98, g2, 24.3)
        ha = R.ease_out(R.seg(g, 26.3, 26.8))
        if ha > 0:
            R.text(ctx, "I hope you'll like it", W / 2, 368 + 14 * (1 - ha), 28, (0.85, 0.92, 1, ha),
                   weight=cairo.FONT_WEIGHT_NORMAL, align="center")
        a3 = R.ease_out(R.seg(g, 24.1, 24.5))
        if a3 > 0:
            lt = g - 24.1
            cx = W / 2
            ctx.save(); ctx.translate(cx, 540)
            R.rrect(ctx, -46, -78, 92, 156, 18)
            ctx.set_source_rgba(1, 1, 1, 0.08 * a3); ctx.fill_preserve()
            ctx.set_source_rgba(1, 1, 1, 0.6 * a3); ctx.set_line_width(3); ctx.stroke()
            cyc = (lt % 1.6) / 1.6 if g < DUR_G - 0.5 else 0.45
            fy = 50 - 90 * R.ease(min(cyc / 0.7, 1))
            fa = a3 * (1 - R.seg(cyc, 0.75, 1.0))
            ctx.arc(0, fy, 13, 0, 2 * math.pi)
            ctx.set_source(R.rad(0, fy, 24, [(0, R.hexc("#ffffff", 0.95 * fa)), (1, R.hexc("#7fe3ff", 0))])); ctx.fill()
            ctx.move_to(0, fy + 14); ctx.line_to(0, min(fy + 60, 66))
            ctx.set_source(R.lin(0, fy, 0, fy + 60, [(0, R.hexc("#7fe3ff", 0.7 * fa)), (1, R.hexc("#7fe3ff", 0))]))
            ctx.set_line_width(6); ctx.set_line_cap(cairo.LINE_CAP_ROUND); ctx.stroke()
            ctx.restore()
            for i in range(3):
                ph = (lt * 1.4 - i * 0.25) % 1 if g < DUR_G - 0.5 else 0.5 - i * 0.12
                ya = 0.25 + 0.75 * (1 - abs(ph - 0.5) * 2)
                y = 452 - i * 18
                for sx in (120, -120):
                    ctx.move_to(cx + sx - 16, y + 9); ctx.line_to(cx + sx, y - 5); ctx.line_to(cx + sx + 16, y + 9)
                ctx.set_source_rgba(0.6, 0.9, 1, ya * a3); ctx.set_line_width(5); ctx.set_line_cap(cairo.LINE_CAP_ROUND); ctx.stroke()
            typed(ctx, ["Swipe up for the experience"], g, 24.2, 25.9, 32, 668, 0, cairo.SolidPattern(1, 1, 1, a3), 0)


def opening(ctx, t, first):
    R.background(ctx, t)
    ctx.set_source(R.rad(W * 0.5, H * 0.45, 560, [(0, R.hexc("#6366f1", 0.25)), (1, R.hexc("#6366f1", 0))])); ctx.paint()
    a = R.ease_out(R.seg(t, 0.05, 0.4))
    R.text(ctx, "BEFORE WE START", W / 2, 230, 20, (0.55, 0.85, 1, a), align="center")
    grad = R.lin(W / 2 - 430, 0, W / 2 + 430, 0, [(0, R.hexc("#7fe3ff")), (0.5, R.hexc("#ffffff")), (1, R.hexc("#c4b5fd"))])
    typed(ctx, ["Let us understand", "the problem first"], t, 0.45, 2.6, 84, 340, 104, grad, PRE)
    fade = R.ease(R.seg(t, PRE - 0.5, PRE))
    if fade > 0:
        ctx.set_source_surface(first, 0, 0); ctx.paint_with_alpha(fade)


# ---------------------------------------------------------------- one frame
def draw(ctx, t, first, last):
    if t < PRE:
        opening(ctx, t, first)
        return
    g = t - PRE
    if g < END0:
        img, frame, _ = shot_image(g)
        for at, d in FADES:                                      # crossfade between shots
            if at <= g < at + d:
                prev, _, _ = shot_image(at - 1e-3)
                a = R.ease(R.seg(g, at, at + d))
                img = cv2.addWeighted(prev, 1 - a, img, a, 0)
        ctx.set_source_surface(to_surface(img), 0, 0); ctx.paint()
        doctor_overlays(ctx, g, frame)
    else:
        ending(ctx, g, last)
    caption(ctx, g)


def video():
    first = to_surface(FR[0])
    last_img, _, _ = shot_image(END0 - 1e-3)
    last = to_surface(last_img)
    tmp = D + "video.part.mp4"
    p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{W}x{H}",
                          "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                          "-pix_fmt", "yuv420p", tmp], stdin=subprocess.PIPE)
    out = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    ctx = cairo.Context(out)
    for m in range(int(round(DUR * FPS))):
        draw(ctx, m / FPS, first, last)
        out.flush(); p.stdin.write(bytes(out.get_data()))
    p.stdin.close()
    if p.wait() == 0:
        os.replace(tmp, D + "video.mp4")


def audio():
    sr = 48000
    n = int(DUR * sr)
    mix = np.zeros((n, 2))
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", D + "gemini.mp4", "-vn", "-ac", "2", "-ar", str(sr), D + "orig.wav"], check=True)
    o, _ = sf.read(D + "orig.wav")
    off = int(PRE * sr)
    o = o[:int(6.6 * sr)]                                      # Gemini's sound for the part played at normal speed
    tt = np.arange(len(o)) / sr
    env = 0.32 * np.clip(tt / 0.4, 0, 1) * np.clip((6.6 - tt) / 0.8, 0, 1)
    mix[off:off + len(o)] += o * env[:, None]
    t = np.arange(n) / sr
    pad = sum(np.sin(2 * np.pi * f * t + i) for i, f in enumerate([110, 164.81, 220, 261.63, 329.63, 493.88])) / 6
    pad *= 0.55 + 0.45 * np.sin(2 * np.pi * 0.2 * t)
    g = t - PRE
    penv = 0.8 * np.clip(t / 0.8, 0, 1) * np.clip((PRE + 0.4 - t) / 0.8, 0, 1)           # opening card
    penv += 0.55 * np.clip((g - 5.8) / 1.0, 0, 1) * np.clip((END0 - 0.2 - g) / 0.6, 0, 1)   # doctors + AI scene, softer
    penv += np.clip((g - END0 + 0.6) / 1.2, 0, 1) * np.clip((DUR - t) / 1.5, 0, 1)          # ending
    mix += (0.11 * pad * np.clip(penv, 0, 1))[:, None]
    rng = np.random.default_rng(1)
    for at, dur in [(PRE - 0.45, 0.8), (PRE + 14.45, 0.7), (PRE + END0 - 0.3, 0.9), (PRE + 21.9, 0.8)]:
        m = int(dur * sr)
        noise = rng.standard_normal(m)
        k = np.linspace(2, 40, m).astype(int)
        sm = np.array([noise[max(0, i - k[i]):i + 1].mean() for i in range(m)])
        sm *= np.sin(np.linspace(0, np.pi, m)) ** 2
        s = int(at * sr)
        mix[s:s + m] += (0.32 * sm / (np.abs(sm).max() + 1e-9))[:, None]
    for name, at in VO:
        v, vsr = sf.read(f"{D}vo/{VOICE}_{name}.wav")
        if vsr != sr:
            v = np.interp(np.arange(0, len(v), vsr / sr), np.arange(len(v)), v)
        v = v / (np.abs(v).max() + 1e-9) * 0.85
        s = int((at + PRE) * sr)
        mix[s:s + len(v)] += v[:n - s, None]
    mix /= max(1.0, np.abs(mix).max() / 0.95)
    sf.write(D + "mix.wav", mix, sr)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "stills":
        first = to_surface(FR[0]); last_img, _, _ = shot_image(END0 - 1e-3); last = to_surface(last_img)
        out = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H); ctx = cairo.Context(out)
        for t in [float(x) for x in sys.argv[2:]]:
            draw(ctx, t, first, last); out.write_to_png(f"{D}v4_{t:05.2f}.png")
    else:
        video(); audio()
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", D + "video.mp4", "-i", D + "mix.wav", "-c:v", "copy",
                        "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", D + "intro_final.part.mp4"], check=True)
        os.replace(D + "intro_final.part.mp4", D + "intro_final.mp4")
