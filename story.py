"""Animated intro for the app: a one-second splash when the app opens, a short patient story that
writes itself word by word as you scroll, and the app's features sliding in one after another.
Pure HTML + CSS (scroll-driven animations); browsers without them simply show everything."""

KNEE_PATHS = [
    "M46 0 L46 66 C46 82 26 86 22 99 C18 112 30 121 43 117 C51 114 55 109 60 109 C65 109 69 114 77 117 "
    "C90 121 102 112 98 99 C94 86 74 82 74 66 L74 0",
    "M22 131 C36 126 48 129 60 127 C72 129 84 126 98 131 C101 139 93 146 80 149 L79 210",
    "M22 131 C19 139 27 146 40 149 L41 210",
    "M55 126 L60 119 L65 126",
    "M86 152 C92 160 92 190 90 210",
]

SPLASH = ("<div class='splash' aria-hidden='true'><div class='splash-in'>"
          "<svg viewBox='0 0 120 210' class='splash-knee'>"
          + "".join(f"<path d='{d}' pathLength='1'/>" for d in KNEE_PATHS) +
          "<line class='splash-scan' x1='8' x2='112' y1='0' y2='0'/></svg>"
          "<div class='splash-t'>Knee OA Grader</div><div class='splash-s'>AI X-ray grading · Kellgren–Lawrence 0–4</div>"
          "</div></div>")

# 18-second intro film. It plays once per visit, muted (browsers only autoplay muted video) in a
# full-screen layer that fades away by itself; "Skip intro" closes it at once.
import os
INTRO_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "intro.mp4")

# the story, one sentence per line; *word* = highlighted
STORY = [
    "Meet *Ravi*, 58 (an example patient). Every morning his knee is *stiff*, and the stairs hurt a little more each month.",
    "His doctor orders a *knee X-ray*. The grade on that X-ray, *KL 0 to 4*, decides what happens next.",
    "But grading by eye is *slow*, and two doctors often give *different grades* to the same X-ray.",
    "Graded too low, treatment starts *late* and the joint keeps wearing out. Graded too high, Ravi *worries* "
    "and pays for treatment he does not need.",
    "So we built an AI that grades a knee X-ray *in seconds*, shows *where it looked*, and explains "
    "*what Ravi can do next*.",
]

FEATURES = [
    ("📤", "Upload any knee X-ray", "A file, a screenshot, a phone photo or a WhatsApp image; one knee or two side by side."),
    ("🛠️", "Clean up and check", "Smooths compressed JPEGs, flips negatives, handles colour-tinted X-rays and refuses pictures that are not knee X-rays."),
    ("🧠", "Grade with AI", "DenseNet121 gives the KL grade 0–4 with a calibrated confidence and an animated severity gauge."),
    ("🔥", "Show where it looked", "A Grad-CAM heatmap highlights the joint space and bone edges that drove the grade."),
    ("📏", "Measure the joint space", "Inner and outer joint space, as a percentage of a typical healthy knee."),
    ("🔩", "Spot a knee replacement", "Metal implants are recognised, so a replaced knee is not given a meaningless grade."),
    ("📝", "Symptoms and exercises", "A six-question symptom check read next to the X-ray, and animated exercises chosen for the grade."),
    ("📄", "Report and follow-up", "A PDF care guide in English, हिंदी or मराठी with a QR code, and a page to compare two X-rays over time."),
]


def _words(line, li):
    out, inside = [], False
    for wi, w in enumerate(line.split(" ")):
        starts = w.startswith("*")
        em = inside or starts
        if starts:
            inside = True
        if w.rstrip(".,;:").endswith("*"):
            inside = False
        clean = w.replace("*", "")
        start = min(4 + wi * 1.9, 46)
        out.append(f"<span class='w{' em' if em else ''}' style='animation-range: cover {start:.1f}% cover {start + 8:.1f}%'>"
                   f"{clean}</span>")
    return " ".join(out)


def story_html():
    lines = "".join(f"<p class='sline'>{_words(l, i)}</p>" for i, l in enumerate(STORY))
    steps = "".join(
        f"<div class='tl-step{' alt' if n % 2 else ''}'><div class='tl-dot'><span>{e}</span></div>"
        f"<div class='tl-card'><div class='tl-n'>Step {n + 1}</div><h5>{t}</h5><p>{d}</p></div></div>"
        for n, (e, t, d) in enumerate(FEATURES))
    return f"""
<div class='story' id='story'>
  <div class='kicker'>🎬 THE STORY</div>
  <h2>Why a knee X-ray grade matters</h2>
  <div class='slines'>{lines}</div>
</div>
<div class='story' id='how'>
  <div class='kicker'>🧭 WHAT THE APP DOES</div>
  <h2>From one X-ray to a full report, step by step</h2>
  <div class='tl'>{steps}</div>
  <div class='tl-cta'><a href='#upload' target='_self'>⬆️ Try it now: upload an X-ray or pick a sample at the top</a></div>
</div>"""
