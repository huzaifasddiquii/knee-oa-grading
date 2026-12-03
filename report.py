"""One-page PDF report for a graded knee X-ray (uses fpdf2, pure Python)."""
import datetime as dt
import tempfile

import cv2
from fpdf import FPDF

from guidance import DISCLAIMER, EAT_COMMON, GUIDANCE, SOURCES, URGENT

BLUE = (27, 100, 190)
INK, MUTED = (25, 25, 25), (102, 102, 102)
HEX = {"0": "#2e7d32", "1": "#9e9d24", "2": "#f9a825", "3": "#ef6c00", "4": "#c62828"}


def _rgb(hex_colour):
    h = hex_colour.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _ascii(text):
    return (str(text).replace("–", "-").replace("—", "-").replace("·", "-").replace("×", "x")
            .encode("latin-1", "replace").decode("latin-1"))


def _png(img, folder, name):
    path = f"{folder}/{name}.png"
    cv2.imwrite(path, img[:, :, ::-1] if img.ndim == 3 else img)
    return path


def _bullets(pdf, items, x=16, w=178, size=9.6, colour=(27, 100, 190)):
    for it in items:
        y = pdf.get_y()
        if y > 272:
            pdf.add_page(); y = pdf.get_y()
        pdf.set_fill_color(*colour); pdf.ellipse(x, y + 1.7, 1.6, 1.6, "F")
        pdf.set_xy(x + 4, y); pdf.set_font("Helvetica", "", size); pdf.set_text_color(*INK)
        pdf.multi_cell(w - 4, 4.6, _ascii(it))
        pdf.set_y(pdf.get_y() + 0.8)


def _section(pdf, title, colour):
    y = pdf.get_y() + 2.5
    if y > 262:
        pdf.add_page(); y = pdf.get_y()
    pdf.set_fill_color(*colour); pdf.rect(12, y, 2.2, 6, "F")
    pdf.set_xy(17, y); pdf.set_font("Helvetica", "B", 11.5); pdf.set_text_color(*INK); pdf.cell(0, 6, _ascii(title))
    pdf.set_y(y + 8)


def _guide_page(pdf, k, classes):
    g = k["grade"]; info = GUIDANCE[g]; col = _rgb(HEX[g])
    pdf.add_page()
    pdf.set_fill_color(*col); pdf.rect(0, 0, 210, 22, "F")
    pdf.set_text_color(*((25, 25, 25) if g in ("1", "2") else (255, 255, 255)))
    pdf.set_font("Helvetica", "B", 15); pdf.set_xy(12, 5)
    pdf.cell(0, 7, _ascii(f"Your result explained: KL {g} - {classes[g]}"))
    pdf.set_font("Helvetica", "", 9.5); pdf.set_xy(12, 13)
    pdf.cell(0, 5, _ascii(f"What it means, what to do, what to eat, how to exercise and what to avoid  |  {k['label']}"))

    # severity scale "you are here"
    y = 27
    pdf.set_font("Helvetica", "B", 8.5)
    for i, (gg, name) in enumerate(classes.items()):
        x = 12 + i * 37.6
        c = _rgb(HEX[gg]); on = gg == g
        if on:
            pdf.set_fill_color(*c)
        else:
            pdf.set_fill_color(*(int(v + (255 - v) * 0.72) for v in c))
        pdf.rect(x, y, 35.6, 7 if not on else 9, "F")
        pdf.set_text_color(*((25, 25, 25) if (not on or gg in ("1", "2")) else (255, 255, 255)))
        pdf.set_xy(x, y + (1 if not on else 2)); pdf.cell(35.6, 5, _ascii(f"KL {gg} {name}"), align="C")
    pdf.set_text_color(*col); pdf.set_font("Helvetica", "B", 8.5)
    pdf.set_xy(12 + int(g) * 37.6, y + 10); pdf.cell(35.6, 4, "YOU ARE HERE", align="C")

    pdf.set_y(y + 16)
    _section(pdf, f"What does this mean?  ({info['level']})", col)
    pdf.set_x(16); pdf.set_font("Helvetica", "", 10); pdf.set_text_color(*INK)
    pdf.multi_cell(178, 5, _ascii(info["meaning"]))
    _section(pdf, "What should you do? (doctor's usual advice)", (27, 100, 190))
    _bullets(pdf, info["doctor"])
    _section(pdf, "What to eat and drink", (46, 125, 50))
    _bullets(pdf, EAT_COMMON, colour=(46, 125, 50))
    _section(pdf, "Exercise and activity", (0, 137, 123))
    _bullets(pdf, info["exercise"], colour=(0, 137, 123))
    _section(pdf, "What to avoid or limit", (198, 40, 40))
    _bullets(pdf, info["avoid"], colour=(198, 40, 40))

    y = pdf.get_y() + 2
    if y > 255:
        pdf.add_page(); y = pdf.get_y()
    pdf.set_fill_color(255, 244, 224); pdf.rect(12, y, 186, 11, "F")
    pdf.set_xy(15, y + 1.5); pdf.set_font("Helvetica", "B", 9); pdf.set_text_color(154, 91, 0)
    pdf.multi_cell(180, 4.2, _ascii(URGENT))
    pdf.set_y(y + 13)
    pdf.set_font("Helvetica", "I", 8.2); pdf.set_text_color(*MUTED); pdf.set_x(12)
    pdf.multi_cell(186, 3.9, _ascii(DISCLAIMER + " " + SOURCES))


def build_report(knees, classes, descriptions, source, performance=None, check_note=""):
    """knees: list of dict(label, grade, probs, gray, heat, severity, confidence_level).
    Two pages per knee: the AI result, then a patient-friendly guide for that KL grade."""
    pdf = FPDF(format="A4", unit="mm")
    pdf.set_auto_page_break(True, margin=14)
    with tempfile.TemporaryDirectory() as tmp:
        for i, k in enumerate(knees):
            pdf.add_page()
            # header band
            pdf.set_fill_color(*BLUE); pdf.rect(0, 0, 210, 26, "F")
            pdf.set_text_color(255, 255, 255); pdf.set_font("Helvetica", "B", 17)
            pdf.set_xy(12, 7); pdf.cell(0, 8, "Knee X-ray AI Grading Report")
            pdf.set_font("Helvetica", "", 9.5); pdf.set_xy(12, 15)
            pdf.cell(0, 6, _ascii(f"Kellgren-Lawrence (KL) grade 0-4  |  Generated {dt.datetime.now():%d %b %Y, %H:%M}"))

            pdf.set_text_color(*MUTED); pdf.set_font("Helvetica", "", 9.5); pdf.set_xy(12, 31)
            pdf.cell(0, 5, _ascii(f"Image: {source}" + (f"   |   {k['label']}" if len(knees) > 1 or 'auto' in k['label'] else "")))

            # grade box
            g = k["grade"]; col = _rgb(HEX[g])
            pdf.set_fill_color(*col); pdf.rect(12, 40, 30, 30, "F")
            pdf.set_text_color(*((25, 25, 25) if g in ("1", "2") else (255, 255, 255)))
            pdf.set_font("Helvetica", "B", 9); pdf.set_xy(12, 43); pdf.cell(30, 5, "KL GRADE", align="C")
            pdf.set_font("Helvetica", "B", 30); pdf.set_xy(12, 50); pdf.cell(30, 14, g, align="C")

            title = "Normal knee (no osteoarthritis)" if g == "0" else f"{classes[g]} osteoarthritis"
            pdf.set_text_color(*col); pdf.set_font("Helvetica", "B", 17); pdf.set_xy(48, 41); pdf.cell(0, 8, _ascii(title))
            pdf.set_text_color(*INK); pdf.set_font("Helvetica", "", 10.5); pdf.set_xy(48, 50)
            pdf.multi_cell(150, 5.2, _ascii(descriptions[g]))
            pdf.set_xy(48, 61); pdf.set_font("Helvetica", "B", 10.5)
            pdf.cell(0, 5.5, _ascii(f"Confidence: {100 * k['probs'][int(g)]:.1f}%  ({k['confidence_level']})"
                                     f"     Severity score: {k['severity']:.1f} / 4"))
            if k.get("range_text"):
                pdf.set_xy(48, 66.5); pdf.set_font("Helvetica", "", 9.5); pdf.set_text_color(27, 63, 115)
                pdf.cell(0, 5, _ascii(k["range_text"] + " (give or take one grade)"))

            # images
            y = 78
            pdf.image(_png(k["gray"], tmp, f"g{i}"), x=12, y=y, w=88)
            pdf.image(_png(k["heat"], tmp, f"h{i}"), x=110, y=y, w=88)
            pdf.set_font("Helvetica", "", 9); pdf.set_text_color(*MUTED)
            pdf.set_xy(12, y + 89); pdf.cell(88, 5, "Enhanced X-ray (CLAHE, model input)", align="C")
            pdf.set_xy(110, y + 89); pdf.cell(88, 5, "Grad-CAM: red = regions that drove the grade", align="C")

            # probability table with bars
            y = 178
            pdf.set_text_color(*INK); pdf.set_font("Helvetica", "B", 11.5); pdf.set_xy(12, y); pdf.cell(0, 6, "Probability for each grade")
            y += 9
            for gg, name in classes.items():
                p = float(k["probs"][int(gg)])
                pdf.set_font("Helvetica", "B" if gg == g else "", 10); pdf.set_text_color(*INK)
                pdf.set_xy(12, y); pdf.cell(40, 6, _ascii(f"KL {gg} - {name}"))
                pdf.set_fill_color(236, 239, 243); pdf.rect(55, y + 1.2, 120, 3.8, "F")
                pdf.set_fill_color(*_rgb(HEX[gg])); pdf.rect(55, y + 1.2, max(120 * p, 0.6), 3.8, "F")
                pdf.set_xy(178, y); pdf.cell(20, 6, f"{100 * p:.1f}%", align="R")
                y += 7.5

            # notes + method
            y += 4
            pdf.set_font("Helvetica", "B", 11.5); pdf.set_xy(12, y); pdf.cell(0, 6, "About this result"); y += 7
            pdf.set_font("Helvetica", "", 9.5); pdf.set_text_color(*INK)
            notes = ["The next page explains what this grade means and gives general advice: what to do, what to eat, "
                     "exercise and what to avoid."]
            if check_note:
                notes.append(check_note)
            notes.append("Model: DenseNet121 (transfer learning) on CLAHE-enhanced 224x224 X-rays, with flip "
                         "test-time augmentation and temperature-calibrated probabilities.")
            if performance:
                t = performance["test"]
                notes.append(f"Test-set performance ({t['n']:,} unseen X-rays): accuracy {100 * t['accuracy']:.1f}%, "
                             f"quadratic weighted kappa {t['qwk']:.3f}, {100 * t['within_one']:.1f}% of predictions "
                             f"within one grade of the radiologist's grade.")
            for n in notes:
                pdf.set_xy(12, y); pdf.multi_cell(186, 4.8, _ascii("- " + n)); y = pdf.get_y() + 1.5

            # disclaimer
            pdf.set_fill_color(253, 243, 243); pdf.rect(12, 270, 186, 15, "F")
            pdf.set_text_color(180, 35, 35); pdf.set_font("Helvetica", "B", 9); pdf.set_xy(15, 272)
            pdf.multi_cell(180, 4.4, _ascii("Research prototype for decision support only. This report is not a medical "
                                            "diagnosis; the grade must be confirmed by a qualified radiologist or "
                                            "orthopaedic doctor."))
            _guide_page(pdf, k, classes)
        return bytes(pdf.output())
