"""PDF reports (fpdf2, pure Python): the result for each knee plus a care guide in English, Hindi or
Marathi, and a one-page follow-up comparison of two X-rays."""
import datetime as dt
import os
import tempfile

import io

import cv2
import segno
from fpdf import FPDF

from guidance import HARDWARE_NOTE
import guidance_i18n
from joint_space import side_names

FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "fonts")

BLUE = (27, 100, 190)
INK, MUTED = (25, 25, 25), (102, 102, 102)
APP_URL = "https://knee-oa-grading-web.streamlit.app"
HEX = {"0": "#2e7d32", "1": "#9e9d24", "2": "#f9a825", "3": "#ef6c00", "4": "#c62828"}


def _rgb(hex_colour):
    h = hex_colour.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _ascii(text):
    return (str(text).replace("–", "-").replace("—", "-").replace("·", "-").replace("×", "x")
            .encode("latin-1", "replace").decode("latin-1"))


class _Text:
    """Picks Helvetica for English and the Noto Devanagari font (with text shaping) for Hindi / Marathi."""
    def __init__(self, pdf, lang):
        self.pdf, self.lang = pdf, lang

    def font(self, style="", size=10, deva=None):
        use = self.lang in ("hi", "mr") if deva is None else deva
        if use:
            _ensure_deva(self.pdf); self.pdf.set_text_shaping(True)
            self.pdf.set_font("Deva", "B" if "B" in style else "", size)
        else:
            self.pdf.set_text_shaping(False)
            self.pdf.set_font("Helvetica", style, size)

    def __call__(self, text, deva=None):
        use = self.lang in ("hi", "mr") if deva is None else deva
        return str(text) if use else _ascii(text)


def _ensure_deva(pdf):
    if "deva" not in pdf.fonts:
        pdf.add_font("Deva", "", os.path.join(FONT_DIR, "NotoSansDevanagari-Regular.ttf"))
        pdf.add_font("Deva", "B", os.path.join(FONT_DIR, "NotoSansDevanagari-Bold.ttf"))
    return False


def _has_non_latin(text):
    try:
        str(text).encode("latin-1")
        return False
    except UnicodeEncodeError:
        return True


def _png(img, folder, name):
    path = f"{folder}/{name}.png"
    cv2.imwrite(path, img[:, :, ::-1] if img.ndim == 3 else img)
    return path


def _bullets(pdf, T, items, x=16, w=178, size=9.4, colour=(27, 100, 190)):
    lh = 5.0 if T.lang in ("hi", "mr") else 4.4
    for it in items:
        y = pdf.get_y()
        if y > 272:
            pdf.add_page(); y = pdf.get_y()
        pdf.set_fill_color(*colour); pdf.ellipse(x, y + 1.9, 1.6, 1.6, "F")
        pdf.set_xy(x + 4, y); T.font("", size); pdf.set_text_color(*INK)
        pdf.multi_cell(w - 4, lh, T(it))
        pdf.set_y(pdf.get_y() + 0.6)


def _section(pdf, T, title, colour):
    y = pdf.get_y() + 2.5
    if y > 262:
        pdf.add_page(); y = pdf.get_y()
    pdf.set_fill_color(*colour); pdf.rect(12, y, 2.2, 6.5, "F")
    pdf.set_xy(17, y); T.font("B", 11.5); pdf.set_text_color(*INK); pdf.cell(0, 6.5, T(title))
    pdf.set_y(y + 8.5)


def _patient_block(pdf, patient, y):
    """One line of patient details under the header band (only the fields that were filled in)."""
    if not patient:
        return y
    parts = [("Patient", patient.get("name")), ("Age", patient.get("age")), ("Sex", patient.get("sex")),
             ("Knee", patient.get("side")), ("X-ray date", patient.get("date")), ("Referred by", patient.get("doctor"))]
    parts = [(k, str(v).strip()) for k, v in parts if v not in (None, "", "Not specified") and str(v).strip()]
    if not parts:
        return y
    pdf.set_fill_color(240, 245, 252); pdf.rect(12, y, 186, 8, "F")
    x = 15
    for k, v in parts:
        pdf.set_text_shaping(False); pdf.set_font("Helvetica", "B", 9); pdf.set_text_color(*BLUE)
        pdf.set_xy(x, y + 1.5); pdf.cell(pdf.get_string_width(k + ": ") + 0.5, 5, k + ":")
        x = pdf.get_x()
        if _has_non_latin(v):
            _ensure_deva(pdf); pdf.set_text_shaping(True); pdf.set_font("Deva", "", 9)
        else:
            pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(*INK); pdf.set_xy(x, y + 1.5)
        pdf.cell(pdf.get_string_width(v) + 5, 5, v if _has_non_latin(v) else _ascii(v))
        x = pdf.get_x()
    pdf.set_text_shaping(False)
    return y + 10


def _guide_page(pdf, k, classes, lang="en"):
    T = _Text(pdf, lang)
    L = guidance_i18n.LABELS[lang]
    content = guidance_i18n.get(lang)
    implant = k.get("implant")
    if implant:
        info = content["implant"]; col = (69, 90, 100)
        level = info["level"][implant["kind"]]
        title, subtitle = L["implant_title"].format(level=level), L["implant_subtitle"]
    else:
        g = k["grade"]; info = content["grades"][g]; col = _rgb(HEX[g])
        title, subtitle = L["title"].format(g=g, name=L["grade_names"][g]), L["subtitle"]
    pdf.add_page()
    pdf.set_fill_color(*col); pdf.rect(0, 0, 210, 24, "F")
    dark_text = not implant and k["grade"] in ("1", "2")
    pdf.set_text_color(*((25, 25, 25) if dark_text else (255, 255, 255)))
    T.font("B", 15); pdf.set_xy(12, 4)
    pdf.cell(0, 8, T(title))
    T.font("", 9.5); pdf.set_xy(12, 13.5)
    pdf.cell(0, 6, T(subtitle) + T(f"  |  {k['label']}", deva=False) if T.lang == "en" else T(subtitle))

    y = 29
    if not implant:
        # severity scale "you are here"
        g = k["grade"]
        for i, gg in enumerate(classes):
            x = 12 + i * 37.6
            c = _rgb(HEX[gg]); on = gg == g
            pdf.set_fill_color(*(c if on else tuple(int(v + (255 - v) * 0.72) for v in c)))
            pdf.rect(x, y, 35.6, 7 if not on else 9, "F")
            pdf.set_text_color(*((25, 25, 25) if (not on or gg in ("1", "2")) else (255, 255, 255)))
            T.font("B", 8.5); pdf.set_xy(x, y + (1 if not on else 2))
            pdf.cell(35.6, 5, T(f"KL {gg} {L['grade_names'][gg]}"), align="C")
        pdf.set_text_color(*col); T.font("B", 8.5)
        pdf.set_xy(12 + int(g) * 37.6, y + 10); pdf.cell(35.6, 5, T(L["here"]), align="C")
        pdf.set_y(y + 17)
        _section(pdf, T, f"{L['meaning']}  ({info['level']})", col)
        meaning = info["meaning"]
    else:
        pdf.set_y(y)
        _section(pdf, T, f"{L['meaning']}  ({level})", col)
        meaning = info["meaning"][implant["kind"]]
    pdf.set_x(16); T.font("", 10); pdf.set_text_color(*INK)
    pdf.multi_cell(178, 5.6 if T.lang != "en" else 5, T(meaning))
    _section(pdf, T, L["doctor"], (27, 100, 190))
    _bullets(pdf, T, info["doctor"])
    if not implant:
        _section(pdf, T, L["eat"], (46, 125, 50))
        _bullets(pdf, T, content["eat"], colour=(46, 125, 50))
    _section(pdf, T, L["exercise"], (0, 137, 123))
    _bullets(pdf, T, info["exercise"], colour=(0, 137, 123))
    _section(pdf, T, L["avoid"], (198, 40, 40))
    _bullets(pdf, T, info["avoid"], colour=(198, 40, 40))

    urgent = info["urgent"] if implant else content["urgent"]
    T.font("B", 9)
    lines = len(pdf.multi_cell(180, 4.6, T(urgent), dry_run=True, output="LINES"))
    box_h = 4 + 4.6 * lines
    y = pdf.get_y() + 2
    if y + box_h > 268:
        pdf.add_page(); y = pdf.get_y()
    pdf.set_fill_color(255, 244, 224); pdf.rect(12, y, 186, box_h, "F")
    pdf.set_xy(15, y + 2); pdf.set_text_color(154, 91, 0)
    pdf.multi_cell(180, 4.6, T(urgent))
    pdf.set_y(y + box_h + 2)
    T.font("", 8.2); pdf.set_text_color(*MUTED); pdf.set_x(12)
    pdf.multi_cell(186, 4.2 if T.lang != "en" else 3.9, T(content["disclaimer"] + " " + content["sources"]))
    pdf.set_text_shaping(False)


def _jsw_text(jsw, knee_side):
    if not jsw:
        return None
    names = side_names(knee_side)
    parts = [f"{names[s]} {v['pct']:.0f}%" for s, v in sorted(jsw["sides"].items())]
    text = ("Joint space (automatic, approximate; % of a typical healthy knee in the test set): " + ", ".join(parts) + ".")
    if jsw.get("ratio") is not None and jsw["ratio"] < 0.8:
        text += f" The {names[jsw['narrower']]} is clearly narrower."
    return text


def _qr(pdf):
    """QR code in the top-right corner of the blue header band: scan to open the app on a phone."""
    buf = io.BytesIO()
    segno.make(APP_URL, error="m").save(buf, kind="png", scale=8, border=2, dark="#0e3d7e", light="#ffffff")
    buf.seek(0)
    pdf.set_fill_color(255, 255, 255); pdf.rect(184.5, 2.5, 21, 21, "F")
    pdf.image(buf, x=185, y=3, w=20, h=20)
    pdf.set_text_color(220, 233, 251); pdf.set_font("Helvetica", "", 7.5)
    pdf.set_xy(150, 16.5); pdf.cell(33, 4, "Scan to open the app", align="R")
    pdf.set_text_color(*INK)


def _symptom_page(pdf, sym, grades):
    """Optional last page: the patient's answers to the short symptom check, next to the X-ray grade."""
    pdf.add_page()
    pdf.set_fill_color(*BLUE); pdf.rect(0, 0, 210, 26, "F")
    pdf.set_text_color(255, 255, 255); pdf.set_font("Helvetica", "B", 17)
    pdf.set_xy(12, 7); pdf.cell(0, 8, "Symptom check")
    pdf.set_font("Helvetica", "", 9.5); pdf.set_xy(12, 15)
    pdf.cell(0, 6, _ascii("How the knee feels, answered by the patient (WOMAC-style, simplified)"))
    _qr(pdf)
    y = 34
    pdf.set_text_color(*INK); pdf.set_font("Helvetica", "B", 13); pdf.set_xy(12, y)
    pdf.cell(0, 7, _ascii(f"Symptom score: {sym['score']} / {sym['max']}  ({sym['pct']:.0f}%)  -  {sym['level']}"))
    y += 9
    pdf.set_fill_color(236, 239, 243); pdf.rect(12, y, 186, 5, "F")
    pdf.set_fill_color(*_rgb(sym["colour"])); pdf.rect(12, y, max(186 * sym["pct"] / 100, 0.8), 5, "F")
    y += 11
    pdf.set_font("Helvetica", "B", 10.5); pdf.set_xy(12, y); pdf.cell(130, 6, "Question"); pdf.cell(0, 6, "Answer"); y += 7
    pdf.set_font("Helvetica", "", 10)
    for q, a in sym["answers"]:
        pdf.set_draw_color(225, 230, 238); pdf.line(12, y, 198, y)
        pdf.set_xy(12, y + 1); pdf.cell(130, 6, _ascii(q)); pdf.set_font("Helvetica", "B", 10); pdf.cell(0, 6, _ascii(a))
        pdf.set_font("Helvetica", "", 10); y += 8
    y += 4
    pdf.set_font("Helvetica", "B", 11.5); pdf.set_xy(12, y); pdf.cell(0, 6, "X-ray and symptoms together"); y += 8
    pdf.set_font("Helvetica", "", 10); pdf.set_xy(12, y)
    pdf.multi_cell(186, 5, _ascii(sym["together"]))
    y = pdf.get_y() + 4
    pdf.set_text_color(*MUTED); pdf.set_font("Helvetica", "", 9); pdf.set_xy(12, y)
    pdf.multi_cell(186, 4.5, _ascii("Doctors decide treatment from the X-ray AND from how much the knee hurts and limits daily "
                                    "life: the two do not always match. This short check is a simplified, unofficial "
                                    "questionnaire in the style of WOMAC, for discussion with a doctor only."))
    pdf.set_text_color(*INK)


def _implant_page(pdf, i, k, tmp, source, patient, n_knees):
    pdf.add_page()
    pdf.set_fill_color(*BLUE); pdf.rect(0, 0, 210, 26, "F")
    pdf.set_text_color(255, 255, 255); pdf.set_font("Helvetica", "B", 17)
    pdf.set_xy(12, 7); pdf.cell(0, 8, "Knee X-ray AI Report")
    pdf.set_font("Helvetica", "", 9.5); pdf.set_xy(12, 15)
    pdf.cell(0, 6, _ascii(f"Knee replacement check  |  Generated {dt.datetime.now():%d %b %Y, %H:%M}"))
    _qr(pdf)
    y = _patient_block(pdf, patient, 29)
    pdf.set_text_color(*MUTED); pdf.set_font("Helvetica", "", 9.5); pdf.set_xy(12, y + 1)
    pdf.cell(0, 5, _ascii(f"Image: {source}" + (f"   |   {k['label']}" if n_knees > 1 else "")))
    y += 9
    imp = k["implant"]; col = (69, 90, 100)
    pdf.set_fill_color(*col); pdf.rect(12, y, 30, 30, "F")
    pdf.set_text_color(255, 255, 255); pdf.set_font("Helvetica", "B", 9); pdf.set_xy(12, y + 4); pdf.cell(30, 5, "IMPLANT", align="C")
    pdf.set_font("Helvetica", "B", 18); pdf.set_xy(12, y + 12); pdf.cell(30, 10, "TKR" if imp["kind"] == "total" else "UKR", align="C")
    title = "Total knee replacement detected" if imp["kind"] == "total" else "Partial knee replacement detected"
    pdf.set_text_color(*col); pdf.set_font("Helvetica", "B", 17); pdf.set_xy(48, y + 1); pdf.cell(0, 8, title)
    pdf.set_text_color(*INK); pdf.set_font("Helvetica", "", 10.5); pdf.set_xy(48, y + 10)
    where = ("Metal parts cover both halves of the knee joint." if imp["kind"] == "total" else
             f"Metal covers one half of the joint only ({side_names(k.get('knee_side'))[imp['side']]}).")
    pdf.multi_cell(150, 5.2, _ascii(where + " The worn joint surfaces were replaced during surgery, so the KL "
                                    "osteoarthritis grade does not apply to this knee and was not computed."))
    y += 38
    img = k["outlined"]
    h_mm = 110; w_mm = min(186, h_mm * img.shape[1] / img.shape[0])
    pdf.image(_png(img, tmp, f"imp{i}"), x=105 - w_mm / 2, y=y, w=w_mm, h=h_mm)
    pdf.set_font("Helvetica", "", 9); pdf.set_text_color(*MUTED); pdf.set_xy(12, y + h_mm + 1)
    pdf.cell(186, 5, "Metal implant outlined in blue (found automatically from its brightness and sharp edges)", align="C")
    y += h_mm + 9
    pdf.set_text_color(*INK); pdf.set_font("Helvetica", "B", 11.5); pdf.set_xy(12, y); pdf.cell(0, 6, "About this result"); y += 7
    pdf.set_font("Helvetica", "", 9.5)
    for n in ["The next page explains life after a knee replacement: follow-up, exercise and what to avoid.",
              "The implant check is a rule-based image analysis (no extra AI model): metal shows as large, flat, "
              "very bright areas with sharp edges at the joint line. It tells a joint replacement apart from "
              "screws or plates. It does not judge whether the implant is loose or well aligned; that needs a surgeon."]:
        pdf.set_xy(12, y); pdf.multi_cell(186, 4.8, _ascii("- " + n)); y = pdf.get_y() + 1.5
    pdf.set_fill_color(253, 243, 243); pdf.rect(12, 270, 186, 15, "F")
    pdf.set_text_color(180, 35, 35); pdf.set_font("Helvetica", "B", 9); pdf.set_xy(15, 272)
    pdf.multi_cell(180, 4.4, _ascii("Research prototype for decision support only. This report is not a medical "
                                    "diagnosis; it must be confirmed by a qualified radiologist or orthopaedic doctor."))


def build_report(knees, classes, descriptions, source, performance=None, check_note="", patient=None, lang="en",
                 symptoms=None):
    """knees: list of dict(label, grade, probs, gray, heat, severity, confidence_level, range_text, jsw,
    hardware, knee_side) or, for a replaced knee, dict(label, implant, outlined, knee_side).
    Two pages per knee: the AI result, then a patient-friendly guide (English, Hindi or Marathi)."""
    pdf = FPDF(format="A4", unit="mm")
    pdf.set_auto_page_break(True, margin=14)
    with tempfile.TemporaryDirectory() as tmp:
        for i, k in enumerate(knees):
            if k.get("implant"):
                _implant_page(pdf, i, k, tmp, source, patient, len(knees))
                _guide_page(pdf, k, classes, lang)
                continue
            pdf.add_page()
            # header band
            pdf.set_fill_color(*BLUE); pdf.rect(0, 0, 210, 26, "F")
            pdf.set_text_color(255, 255, 255); pdf.set_font("Helvetica", "B", 17)
            pdf.set_xy(12, 7); pdf.cell(0, 8, "Knee X-ray AI Grading Report")
            pdf.set_font("Helvetica", "", 9.5); pdf.set_xy(12, 15)
            pdf.cell(0, 6, _ascii(f"Kellgren-Lawrence (KL) grade 0-4  |  Generated {dt.datetime.now():%d %b %Y, %H:%M}"))
            _qr(pdf)

            py = _patient_block(pdf, patient, 29)
            off = py - 29                                  # everything below moves down by the patient line
            pdf.set_text_color(*MUTED); pdf.set_font("Helvetica", "", 9.5); pdf.set_xy(12, 31 + off)
            pdf.cell(0, 5, _ascii(f"Image: {source}" + (f"   |   {k['label']}" if len(knees) > 1 or 'auto' in k['label'] else "")))

            # grade box
            g = k["grade"]; col = _rgb(HEX[g])
            pdf.set_fill_color(*col); pdf.rect(12, 40 + off, 30, 30, "F")
            pdf.set_text_color(*((25, 25, 25) if g in ("1", "2") else (255, 255, 255)))
            pdf.set_font("Helvetica", "B", 9); pdf.set_xy(12, 43 + off); pdf.cell(30, 5, "KL GRADE", align="C")
            pdf.set_font("Helvetica", "B", 30); pdf.set_xy(12, 50 + off); pdf.cell(30, 14, g, align="C")

            title = "Normal knee (no osteoarthritis)" if g == "0" else f"{classes[g]} osteoarthritis"
            pdf.set_text_color(*col); pdf.set_font("Helvetica", "B", 17); pdf.set_xy(48, 41 + off); pdf.cell(0, 8, _ascii(title))
            pdf.set_text_color(*INK); pdf.set_font("Helvetica", "", 10.5); pdf.set_xy(48, 50 + off)
            pdf.multi_cell(150, 5.2, _ascii(descriptions[g]))
            pdf.set_xy(48, 61 + off); pdf.set_font("Helvetica", "B", 10.5)
            pdf.cell(0, 5.5, _ascii(f"Confidence: {100 * k['probs'][int(g)]:.1f}%  ({k['confidence_level']})"
                                     f"     Severity score: {k['severity']:.1f} / 4"))
            if k.get("range_text"):
                pdf.set_xy(48, 66.5 + off); pdf.set_font("Helvetica", "", 9.5); pdf.set_text_color(27, 63, 115)
                pdf.cell(0, 5, _ascii(k["range_text"] + " (give or take one grade)"))

            # images
            y = 78 + off
            pdf.image(_png(k["gray"], tmp, f"g{i}"), x=20, y=y, w=78)
            pdf.image(_png(k["heat"], tmp, f"h{i}"), x=112, y=y, w=78)
            pdf.set_font("Helvetica", "", 9); pdf.set_text_color(*MUTED)
            pdf.set_xy(20, y + 79); pdf.cell(78, 5, "Enhanced X-ray (CLAHE, model input)", align="C")
            pdf.set_xy(112, y + 79); pdf.cell(78, 5, "Grad-CAM: red = regions that drove the grade", align="C")

            # probability table with bars
            y = 166 + off
            pdf.set_text_color(*INK); pdf.set_font("Helvetica", "B", 11.5); pdf.set_xy(12, y); pdf.cell(0, 6, "Probability for each grade")
            y += 9
            for gg, name in classes.items():
                p = float(k["probs"][int(gg)])
                pdf.set_font("Helvetica", "B" if gg == g else "", 10); pdf.set_text_color(*INK)
                pdf.set_xy(12, y); pdf.cell(40, 6, _ascii(f"KL {gg} - {name}"))
                pdf.set_fill_color(236, 239, 243); pdf.rect(55, y + 1.2, 120, 3.8, "F")
                pdf.set_fill_color(*_rgb(HEX[gg])); pdf.rect(55, y + 1.2, max(120 * p, 0.6), 3.8, "F")
                pdf.set_xy(178, y); pdf.cell(20, 6, f"{100 * p:.1f}%", align="R")
                y += 6.8

            # notes + method
            y += 4
            pdf.set_font("Helvetica", "B", 11.5); pdf.set_xy(12, y); pdf.cell(0, 6, "About this result"); y += 7
            pdf.set_font("Helvetica", "", 9.5); pdf.set_text_color(*INK)
            notes = ["The next page explains what this grade means and gives general advice: what to do, what to eat, "
                     "exercise and what to avoid."]
            if check_note:
                notes.append(check_note)
            jt = _jsw_text(k.get("jsw"), k.get("knee_side"))
            if jt:
                notes.append(jt)
            if k.get("hardware"):
                notes.append(HARDWARE_NOTE)
            notes.append("Model: DenseNet121 (transfer learning) on CLAHE-enhanced 224x224 X-rays, with flip "
                         "test-time augmentation and temperature-calibrated probabilities.")
            if performance:
                t = performance["test"]
                notes.append(f"Test-set performance ({t['n']:,} unseen X-rays): accuracy {100 * t['accuracy']:.1f}%, "
                             f"quadratic weighted kappa {t['qwk']:.3f}, {100 * t['within_one']:.1f}% of predictions "
                             f"within one grade of the radiologist's grade.")
            pdf.set_auto_page_break(False)
            for n in notes:
                pdf.set_xy(12, y); pdf.multi_cell(186, 4.5, _ascii("- " + n)); y = pdf.get_y() + 1.2

            # disclaimer
            dy = max(y + 2, 270)
            pdf.set_fill_color(253, 243, 243); pdf.rect(12, dy, 186, 13, "F")
            pdf.set_text_color(180, 35, 35); pdf.set_font("Helvetica", "B", 9); pdf.set_xy(15, dy + 1.5)
            pdf.multi_cell(180, 4.4, _ascii("Research prototype for decision support only. This report is not a medical "
                                            "diagnosis; the grade must be confirmed by a qualified radiologist or "
                                            "orthopaedic doctor."))
            pdf.set_auto_page_break(True, margin=14)
            if dy > 280:
                print("WARNING: page 1 is too full", dy)
            _guide_page(pdf, k, classes, lang)
        if symptoms:
            _symptom_page(pdf, symptoms, [k.get("grade") for k in knees])
        return bytes(pdf.output())


def build_comparison_report(before, after, summary, rows, patient=None):
    """One-page follow-up report. before/after: dict(title, date, grade or None, implant kind or None,
    image (RGB heatmap or outlined implant), jsw_image or None); summary: (headline, text);
    rows: list of (measure, earlier, later, change)."""
    pdf = FPDF(format="A4", unit="mm")
    pdf.set_auto_page_break(False)
    pdf.add_page()
    with tempfile.TemporaryDirectory() as tmp:
        pdf.set_fill_color(*BLUE); pdf.rect(0, 0, 210, 26, "F")
        pdf.set_text_color(255, 255, 255); pdf.set_font("Helvetica", "B", 17)
        pdf.set_xy(12, 7); pdf.cell(0, 8, "Knee X-ray Follow-up Comparison")
        pdf.set_font("Helvetica", "", 9.5); pdf.set_xy(12, 15)
        pdf.cell(0, 6, _ascii(f"Earlier vs later X-ray of the same knee  |  Generated {dt.datetime.now():%d %b %Y, %H:%M}"))
        _qr(pdf)
        y = _patient_block(pdf, patient, 29)

        # verdict
        head, text = summary
        pdf.set_fill_color(234, 242, 253); pdf.rect(12, y + 1, 186, 22, "F")
        pdf.set_text_color(*BLUE); pdf.set_font("Helvetica", "B", 14); pdf.set_xy(16, y + 3); pdf.cell(0, 7, _ascii(head))
        pdf.set_text_color(*INK); pdf.set_font("Helvetica", "", 9.8); pdf.set_xy(16, y + 11)
        pdf.multi_cell(178, 4.7, _ascii(text))
        y += 27

        # side-by-side images
        for j, side in enumerate((before, after)):
            x = 12 + j * 96
            pdf.set_font("Helvetica", "B", 11); pdf.set_text_color(*INK); pdf.set_xy(x, y)
            pdf.cell(90, 6, _ascii(side["title"] + (f"  ({side['date']})" if side.get("date") else "")))
            if side.get("grade") is not None:
                col = _rgb(HEX[side["grade"]]); lab = f"KL {side['grade']}"
            else:
                col = (69, 90, 100); lab = "Implant"
            pdf.set_fill_color(*col); pdf.rect(x + 66, y, 24, 6.5, "F")
            pdf.set_text_color(*((25, 25, 25) if side.get("grade") in ("1", "2") else (255, 255, 255)))
            pdf.set_xy(x + 66, y + 0.6); pdf.cell(24, 5.5, lab, align="C")
            img = side["image"]
            w = 90; h = w * img.shape[0] / img.shape[1]
            if h > 90:
                h = 90; w = h * img.shape[1] / img.shape[0]
            pdf.image(_png(img, tmp, f"c{j}"), x=x + (90 - w) / 2, y=y + 8, w=w, h=h)
        y += 102

        # table
        pdf.set_font("Helvetica", "B", 11.5); pdf.set_text_color(*INK); pdf.set_xy(12, y); pdf.cell(0, 6, "What changed")
        y += 8
        widths = (70, 38, 38, 40)
        pdf.set_fill_color(236, 239, 243); pdf.rect(12, y, 186, 7, "F")
        pdf.set_font("Helvetica", "B", 9.5)
        for c, (t, w) in enumerate(zip(("Measure", "Earlier", "Later", "Change"), widths)):
            pdf.set_xy(12 + sum(widths[:c]) + 2, y + 1); pdf.cell(w - 4, 5, t)
        y += 8
        pdf.set_font("Helvetica", "", 9.5)
        for r in rows:
            for c, (t, w) in enumerate(zip(r, widths)):
                pdf.set_xy(12 + sum(widths[:c]) + 2, y); pdf.cell(w - 4, 5.5, _ascii(t))
            pdf.set_draw_color(225, 229, 235); pdf.line(12, y + 6.5, 198, y + 6.5)
            y += 7.5

        y += 4
        pdf.set_font("Helvetica", "", 9); pdf.set_text_color(*MUTED)
        for n in ["Severity score = probability-weighted average grade (0-4); it can change a little even when the grade "
                  "stays the same.",
                  "Joint space = automatic, approximate measurement, as a % of a typical healthy knee in the test set. "
                  "Differences in knee position, rotation or X-ray quality between the two images can change all "
                  "measures, so a doctor should compare the original X-rays."]:
            pdf.set_xy(12, y); pdf.multi_cell(186, 4.4, _ascii("- " + n)); y = pdf.get_y() + 1
        pdf.set_fill_color(253, 243, 243); pdf.rect(12, 272, 186, 13, "F")
        pdf.set_text_color(180, 35, 35); pdf.set_font("Helvetica", "B", 9); pdf.set_xy(15, 273.5)
        pdf.multi_cell(180, 4.4, _ascii("Research prototype for decision support only. This comparison is not a medical "
                                        "diagnosis; changes must be confirmed by a radiologist or orthopaedic doctor."))
        return bytes(pdf.output())
