"""Final intro film: the Gemini clip (0-10 s) with synced captions and KL 2 / KL 4 report badges, then
our ending (10-18 s): 'Our AI model solves this problem' streams in, then 'Let's explore / Swipe up'.
Audio: Gemini sound (ducked), a soft pad, two whooshes and the voiceover, all placed to the frame."""
import math
import os
import subprocess
import sys

import cairocffi as cairo
import cv2
import numpy as np
import soundfile as sf

sys.path.insert(0, "/home/claude/intro")
import render as R                                  # helpers: text, lin, rad, rrect, ease, background...

W, H, FPS = 1280, 720, 24
PRE = 3.4                 # opening card before the Gemini clip: 'Let us understand the problem first'
DUR = 18.0 + PRE
D = "/home/claude/film2/"
VOICE = "am_michael"
# (file, start time in the film)
VO = [("l1", 0.15), ("l2", 3.2), ("l3", 5.85), ("l3b", 8.45), ("l4", 10.6), ("l5", 15.0)]
CAPS = [("This is Ravi.", 0.15, 1.25), ("His knee hurts, every single day.", 1.45, 3.4),
        ("Inside, the cartilage cushion wears away.", 3.25, 5.8), ("Two doctors.", 5.85, 6.55),
        ("Grade two... or grade four?", 6.6, 8.35), ("This is where our AI steps in.", 8.45, 10.2)]


def caption(ctx, t):
    for s, a, b in CAPS:
        if a <= t < b + 0.2:
            al = R.seg(t, a, a + 0.15) * (1 - R.seg(t, b, b + 0.2))
            ctx.select_font_face(R.FONT, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
            ctx.set_font_size(30)
            w = ctx.text_extents(s)[4]
            R.rrect(ctx, W / 2 - w / 2 - 22, 636, w + 44, 52, 26)
            ctx.set_source_rgba(0.02, 0.04, 0.12, 0.62 * al); ctx.fill()
            R.text(ctx, s, W / 2, 672, 30, (1, 1, 1, al), align="center")


def badge(ctx, x, y, label, colour, t, t0):
    s = R.back_out(R.seg(t, t0, t0 + 0.35)) * (1 - R.ease(R.seg(t, 7.95, 8.25)))   # gone before the AI scene
    if s < 0.02:
        return
    ctx.save(); ctx.translate(x, y); ctx.rotate(-0.12); ctx.scale(s, s)
    R.rrect(ctx, -78, -40, 156, 80, 18)
    ctx.set_source_rgba(0, 0, 0, 0.25); ctx.fill()
    R.rrect(ctx, -80, -44, 156, 80, 18)
    ctx.set_source(R.lin(-80, 0, 80, 0, [(0, R.hexc(colour)), (1, R.hexc(colour, 0.85))])); ctx.fill_preserve()
    ctx.set_source_rgba(1, 1, 1, 0.9); ctx.set_line_width(3); ctx.stroke()
    R.text(ctx, label, -2, 14, 44, (1, 1, 1, 1), align="center")
    ctx.restore()


def ending(ctx, t, last):
    """10-18 s. `last` is the Gemini clip's last frame as a cairo surface (for the crossfade)."""
    lt = t - 10.0
    R.background(ctx, t)
    ctx.set_source(R.rad(W * 0.5 + 160 * math.sin(t * 0.7), H * 0.45, 560, [(0, R.hexc("#3b82f6", 0.28)), (1, R.hexc("#3b82f6", 0))]))
    ctx.paint()
    # crossfade out of the clip, slightly zooming and darkening
    fade = 1 - R.ease(R.seg(lt, 0.0, 0.7))
    if fade > 0:
        ctx.save()
        z = 1 + 0.06 * (1 - fade)
        ctx.translate(W / 2, H / 2); ctx.scale(z, z); ctx.translate(-W / 2, -H / 2)
        ctx.set_source_surface(last, 0, 0); ctx.paint_with_alpha(fade)
        ctx.restore()
    grad = R.lin(W / 2 - 430, 0, W / 2 + 430, 0, [(0, R.hexc("#7fe3ff")), (0.5, R.hexc("#ffffff")), (1, R.hexc("#ff9ad5"))])
    # part 1: "Our AI model / solves this problem" streams in with the voice (10.6 - 12.8 s)
    a1 = 1 - R.ease(R.seg(lt, 4.55, 4.95))                     # moves away before "Let's explore"
    if a1 > 0:
        lines = ["Our AI model", "solves this problem"]
        total = sum(len(l) for l in lines)
        shown = int(total * R.seg(lt, 0.6, 2.8) + 0.999)
        n = 0
        ctx.push_group()
        for i, l in enumerate(lines):
            part = l[:max(0, min(len(l), shown - n))]
            n += len(l)
            ctx.select_font_face(R.FONT, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
            ctx.set_font_size(88)
            fw = ctx.text_extents(l)[4]
            x, y = W / 2 - fw / 2, 290 + i * 108
            R.text(ctx, part, x, y, 88, source=grad)
            typing = 0 < len(part) < len(l) or (i == 1 and len(part) == len(l) and lt < 3.6 and int(t * 4) % 2 == 0)
            if typing or (i == 0 and len(part) == len(l) and shown - n == 0):
                cw = ctx.text_extents(part)[4] if part else 0
                ctx.rectangle(x + cw + 6, y - 72, 7, 84); ctx.set_source_rgba(1, 1, 1, 0.9); ctx.fill()
        sub = R.seg(lt, 3.2, 3.6)
        R.text(ctx, "One X-ray  ·  one clear KL grade  ·  explained", W / 2, 500, 28, (0.85, 0.92, 1, sub),
               weight=cairo.FONT_WEIGHT_NORMAL, align="center")
        sw = R.ease(R.seg(lt, 2.8, 3.3))
        if sw > 0:
            ctx.set_source(R.lin(0, 0, W, 0, [(0, R.hexc("#7fe3ff", 0)), (0.5, R.hexc("#ffffff", 0.9)), (1, R.hexc("#ff9ad5", 0))]))
            R.rrect(ctx, W / 2 - 320 * sw, 440, 640 * sw, 5, 2.5); ctx.fill()
        ctx.pop_group_to_source()
        ctx.paint_with_alpha(a1)
    # part 2: "Let's explore" + swipe up (from 14.9 s, holds to the end)
    a2 = R.ease_out(R.seg(lt, 4.9, 5.4))
    if a2 > 0:
        dy = 30 * (1 - a2)
        R.text(ctx, "Let's explore", W / 2, 300 + dy, 104, source=R.lin(W / 2 - 340, 0, W / 2 + 340, 0,
               [(0, R.hexc("#7fe3ff", a2)), (0.5, R.hexc("#ffffff", a2)), (1, R.hexc("#c4b5fd", a2))]), align="center")
        R.text(ctx, "Knee OA Grader", W / 2, 352 + dy, 26, (0.75, 0.85, 1, a2), weight=cairo.FONT_WEIGHT_NORMAL, align="center")
        a3 = R.ease_out(R.seg(lt, 5.5, 5.9))
        if a3 > 0:
            cx = W / 2
            # phone outline with a finger swiping up
            ctx.save(); ctx.translate(cx, 520)
            R.rrect(ctx, -46, -78, 92, 156, 18)
            ctx.set_source_rgba(1, 1, 1, 0.08 * a3); ctx.fill_preserve()
            ctx.set_source_rgba(1, 1, 1, 0.6 * a3); ctx.set_line_width(3); ctx.stroke()
            cyc = (lt - 5.5) % 1.4 / 1.4 if lt < 7.6 else 0.45          # loop, then rest mid-swipe at the end
            fy = 50 - 90 * R.ease(min(cyc / 0.7, 1))
            fa = a3 * (1 - R.seg(cyc, 0.75, 1.0))
            ctx.arc(0, fy, 13, 0, 2 * math.pi)
            ctx.set_source(R.rad(0, fy, 24, [(0, R.hexc("#ffffff", 0.95 * fa)), (1, R.hexc("#7fe3ff", 0))])); ctx.fill()
            ctx.move_to(0, fy + 14); ctx.line_to(0, min(fy + 60, 66))
            ctx.set_source(R.lin(0, fy, 0, fy + 60, [(0, R.hexc("#7fe3ff", 0.7 * fa)), (1, R.hexc("#7fe3ff", 0))]))
            ctx.set_line_width(6); ctx.set_line_cap(cairo.LINE_CAP_ROUND); ctx.stroke()
            ctx.restore()
            # chevrons
            for i in range(3):
                ph = ((lt - 5.5) * 1.6 - i * 0.25) % 1 if lt < 7.6 else 0.5 - i * 0.12
                ya = 0.25 + 0.75 * (1 - abs(ph - 0.5) * 2)
                y = 430 - i * 18
                ctx.move_to(cx + 120 - 16, y + 9); ctx.line_to(cx + 120, y - 5); ctx.line_to(cx + 120 + 16, y + 9)
                ctx.move_to(cx - 120 - 16, y + 9); ctx.line_to(cx - 120, y - 5); ctx.line_to(cx - 120 + 16, y + 9)
                ctx.set_source_rgba(0.6, 0.9, 1, ya * a3); ctx.set_line_width(5); ctx.set_line_cap(cairo.LINE_CAP_ROUND); ctx.stroke()
            R.text(ctx, "Swipe up", W / 2, 642, 30, (1, 1, 1, a3), align="center")


def opening(ctx, t, first):
    """0 - PRE s: the question card, typed with the voice, then a crossfade into the clip's first frame."""
    R.background(ctx, t)
    ctx.set_source(R.rad(W * 0.5, H * 0.45, 560, [(0, R.hexc("#6366f1", 0.25)), (1, R.hexc("#6366f1", 0))])); ctx.paint()
    a = R.ease_out(R.seg(t, 0.05, 0.4))
    R.text(ctx, "BEFORE WE START", W / 2, 230, 20, (0.55, 0.85, 1, a), align="center")
    grad = R.lin(W / 2 - 430, 0, W / 2 + 430, 0, [(0, R.hexc("#7fe3ff")), (0.5, R.hexc("#ffffff")), (1, R.hexc("#c4b5fd"))])
    lines = ["Let us understand", "the problem first"]
    total = sum(len(l) for l in lines)
    shown = int(total * R.seg(t, 0.45, 2.6) + 0.999)
    n = 0
    for i, l in enumerate(lines):
        part = l[:max(0, min(len(l), shown - n))]
        n += len(l)
        ctx.select_font_face(R.FONT, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
        ctx.set_font_size(84)
        fw = ctx.text_extents(l)[4]
        x, y = W / 2 - fw / 2, 340 + i * 104
        R.text(ctx, part, x, y, 84, source=grad)
        if (0 < len(part) < len(l)) or (i == 1 and len(part) == len(l) and int(t * 4) % 2 == 0):
            cw = ctx.text_extents(part)[4] if part else 0
            ctx.rectangle(x + cw + 6, y - 68, 7, 80); ctx.set_source_rgba(1, 1, 1, 0.9); ctx.fill()
    fade = R.ease(R.seg(t, PRE - 0.5, PRE))
    if fade > 0:
        ctx.set_source_surface(first, 0, 0); ctx.paint_with_alpha(fade)


def to_surface(bgr):
    h, w = bgr.shape[:2]
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
    buf = np.ndarray((h, surf.get_stride() // 4, 4), np.uint8, buffer=surf.get_data())
    buf[:, :w, :3] = bgr; buf[:, :w, 3] = 255
    surf.mark_dirty()
    return surf


def video():
    cap = cv2.VideoCapture(D + "gemini.mp4")
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(f, (W, H)) if f.shape[1] != W else f)
    last = to_surface(frames[-1])
    first = to_surface(frames[0])
    tmp = D + "video.part.mp4"
    p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{W}x{H}",
                          "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                          "-pix_fmt", "yuv420p", tmp], stdin=subprocess.PIPE)
    out = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    ctx = cairo.Context(out)
    for m in range(int(round(DUR * FPS))):
        if m < int(round(PRE * FPS)):
            opening(ctx, m / FPS, first)
            out.flush(); p.stdin.write(bytes(out.get_data()))
            continue
        n = m - int(round(PRE * FPS))
        t = n / FPS
        if n < len(frames):
            ctx.set_source_surface(to_surface(frames[n]), 0, 0); ctx.paint()
            badge(ctx, 250, 470, "KL 2", "#f59e0b", t, 6.7)           # on Doctor A's side, with "grade two"
            badge(ctx, 1080, 470, "KL 4", "#ef4444", t, 7.6)          # on Doctor B's side, with "grade four"
        else:
            ending(ctx, t, last)
        caption(ctx, t)
        out.flush()
        p.stdin.write(bytes(out.get_data()))
    p.stdin.close()
    if p.wait() == 0:
        os.replace(tmp, D + "video.mp4")


def audio():
    sr = 48000
    n = int(DUR * sr)
    mix = np.zeros((n, 2))
    # Gemini's own sound, quieter under the voice, gone by 10.4 s
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", D + "gemini.mp4", "-vn", "-ac", "2", "-ar", str(sr), D + "orig.wav"], check=True)
    o, _ = sf.read(D + "orig.wav")
    off = int(PRE * sr)
    o = o[:n - off]
    env = np.ones(len(o)) * 0.32
    tt = np.arange(len(o)) / sr
    env *= np.clip((10.4 - tt) / 0.8, 0, 1) * np.clip(tt / 0.4, 0, 1)
    mix[off:off + len(o)] += o * env[:, None]
    # soft pad (A minor add9) swelling in for the ending
    t = np.arange(n) / sr
    pad = sum(np.sin(2 * np.pi * f * t + i) for i, f in enumerate([110, 164.81, 220, 261.63, 329.63, 493.88])) / 6
    pad *= 0.5 + 0.5 * np.sin(2 * np.pi * 0.25 * t)                 # slow movement
    penv = np.clip((t - 9.4 - PRE) / 1.6, 0, 1) * np.clip((DUR - t) / 1.5, 0, 1)
    penv += 0.8 * np.clip(t / 0.8, 0, 1) * np.clip((PRE + 0.4 - t) / 0.8, 0, 1)      # under the opening card
    mix += (0.11 * pad * penv)[:, None]
    # two whooshes (filtered noise rising) at the transitions
    rng = np.random.default_rng(1)
    for at, dur in [(PRE - 0.45, 0.8), (9.7 + PRE, 0.9), (14.6 + PRE, 0.8)]:
        m = int(dur * sr)
        noise = rng.standard_normal(m)
        k = np.linspace(2, 40, m).astype(int)
        sm = np.array([noise[max(0, i - k[i]):i + 1].mean() for i in range(m)])
        sm *= np.sin(np.linspace(0, np.pi, m)) ** 2
        s = int(at * sr)
        mix[s:s + m] += (0.35 * sm / (np.abs(sm).max() + 1e-9))[:, None]
    # voiceover
    for name, at in [("l0", 0.35 - PRE)] + VO:
        at += PRE
        v, vsr = sf.read(f"{D}vo/{VOICE}_{name}.wav")
        if vsr != sr:
            v = np.interp(np.arange(0, len(v), vsr / sr), np.arange(len(v)), v)
        v = v / (np.abs(v).max() + 1e-9) * 0.85
        s = int(at * sr)
        mix[s:s + len(v)] += v[:n - s, None]
    mix /= max(1.0, np.abs(mix).max() / 0.95)
    sf.write(D + "mix.wav", mix, sr)


if __name__ == "__main__":
    if "stills" in sys.argv:
        cap = cv2.VideoCapture(D + "gemini.mp4"); frames = []
        while True:
            ok, f = cap.read()
            if not ok: break
            frames.append(f)
        last = to_surface(frames[-1])
        out = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H); ctx = cairo.Context(out)
        for t in [float(x) for x in sys.argv[2:]]:
            n = int(t * FPS)
            if n < len(frames):
                ctx.set_source_surface(to_surface(frames[n]), 0, 0); ctx.paint()
                badge(ctx, 250, 470, "KL 2", "#f59e0b", t, 6.7); badge(ctx, 1080, 470, "KL 4", "#ef4444", t, 7.6)
            else:
                ending(ctx, t, last)
            caption(ctx, t)
            out.write_to_png(f"{D}s_{t:05.2f}.png")
    else:
        video(); audio()
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", D + "video.mp4", "-i", D + "mix.wav", "-c:v", "copy",
                        "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", D + "intro_final.part.mp4"], check=True)
        os.replace(D + "intro_final.part.mp4", D + "intro_final.mp4")
