"""Tests for the added features: knee replacement check, joint space measurement, two-knee X-rays with
one replaced knee, PDF reports in three languages and the follow-up comparison page."""
import os
import sys

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import implant  # noqa: E402
import joint_space  # noqa: E402
from knee_engine import KneeEngine  # noqa: E402
from report import build_comparison_report, build_report  # noqa: E402
from synth_implant import paint, screws  # noqa: E402

NAMES = ["kl0_normal", "kl1_doubtful", "kl2_minimal", "kl3_moderate", "kl4_severe"]


def sample(g):
    return cv2.imread(os.path.join(ROOT, "samples", NAMES[g] + ".png"), cv2.IMREAD_GRAYSCALE)


def png(img):
    return cv2.imencode(".png", img)[1].tobytes()


@pytest.fixture(scope="module")
def engine():
    return KneeEngine()


# ---------------------------------------------------------------- implant check
@pytest.mark.parametrize("g", range(5))
def test_normal_knees_have_no_implant(g):
    assert not implant.detect(sample(g))["found"]


@pytest.mark.parametrize("g", [1, 2])
def test_total_and_partial_replacements_are_found(g):
    img = cv2.resize(sample(g), (224, 224), interpolation=cv2.INTER_AREA)
    d = implant.detect(paint(img, "total", seed=g, level=253))
    assert d["found"] and d["kind"] == "total"
    for side in ("left", "right"):
        d = implant.detect(paint(img, "partial", side, seed=g, level=253))
        assert d["found"] and d["kind"] == "partial" and d["side"] == side


def test_screws_are_hardware_not_a_replacement(engine):
    img = cv2.resize(sample(2), (224, 224), interpolation=cv2.INTER_AREA)
    assert implant.detect(screws(img))["kind"] == "hardware"
    k = engine.analyse(png(screws(img)))["knees"][0]
    assert k["hardware"] and k["probs"] is not None          # still graded, with a note


def test_engine_skips_kl_grade_for_a_replaced_knee(engine):
    img = cv2.resize(sample(2), (224, 224), interpolation=cv2.INTER_AREA)
    r = engine.analyse(png(cv2.resize(paint(img, "total", seed=5, level=253), (500, 500))))
    k = r["knees"][0]
    assert r["status"] == "ok" and k["implant"]["kind"] == "total" and k["probs"] is None
    assert k["outlined"].ndim == 3


def test_two_knees_one_replaced(engine):
    a = cv2.resize(sample(2), (224, 224), interpolation=cv2.INTER_AREA)
    b = cv2.resize(sample(0), (224, 224), interpolation=cv2.INTER_AREA)
    both = np.hstack([paint(a, "total", seed=3, level=253), np.full((224, 30), 20, np.uint8), b])
    r = engine.analyse(png(both))
    assert r["mode"] == "bilateral" and len(r["knees"]) == 2
    assert "implant" in r["knees"][0] and r["knees"][1]["probs"] is not None


# ---------------------------------------------------------------- joint space
def test_joint_space_is_measured_and_narrower_in_severe_knees():
    clahe = cv2.createCLAHE(2.0, (8, 8))
    narrowest = []
    for g in range(5):
        m = joint_space.measure(clahe.apply(cv2.resize(sample(g), (224, 224), interpolation=cv2.INTER_AREA)))
        assert m is not None and set(m["sides"]) == {"left", "right"}
        narrowest.append(min(s["pct"] for s in m["sides"].values()))
    assert narrowest[3] < 60 and narrowest[4] < 60            # KL 3 and KL 4 samples: clear narrowing
    assert joint_space.side_names("Right")["right"].startswith("inner")
    assert joint_space.side_names("Left")["left"].startswith("inner")


# ---------------------------------------------------------------- PDF reports
@pytest.mark.parametrize("lang", ["en", "hi", "mr"])
def test_reports_in_three_languages(engine, lang):
    k = engine.analyse(png(sample(3)))["knees"][0]
    p = k["probs"]
    item = dict(label="Knee", grade="3", probs=p, gray=k["gray"], heat=engine.overlay(k["gray"], k["cam"]),
                severity=float(p @ np.arange(5)), confidence_level="High confidence", range_text="x",
                jsw=k["jsw"], hardware=False, knee_side="Right")
    img = cv2.resize(sample(2), (224, 224), interpolation=cv2.INTER_AREA)
    ik = engine.analyse(png(paint(img, "total", seed=5, level=253)))["knees"][0]
    imp = dict(label="Knee", implant=ik["implant"], outlined=ik["outlined"], knee_side="Left")
    patient = dict(name="रमेश पाटील" if lang != "en" else "Test Patient", age="62", sex="Male", side="Right",
                   date="18 Dec 2026", doctor="")
    pdf = build_report([item, imp], engine.info["classes"], engine.info["descriptions"], "test.png",
                       engine.performance, "", patient, lang)
    assert pdf[:4] == b"%PDF" and pdf.count(b"/Type /Page\n") + pdf.count(b"/Type /Page ") + pdf.count(b"/Type/Page") >= 1


def test_comparison_report():
    img = np.stack([sample(1)] * 3, axis=-1)
    pdf = build_comparison_report(dict(title="Earlier X-ray", date="1 Jan 2025", grade="1", image=img),
                                  dict(title="Later X-ray", date="1 Jan 2026", grade="3", image=img),
                                  ("Progressed: KL 1 -> KL 3", "text"), [("KL grade", "KL 1", "KL 3", "+2")],
                                  dict(name="Test"))
    assert pdf[:4] == b"%PDF"


# ---------------------------------------------------------------- follow-up page
def test_compare_page_example_runs():
    at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=240).run()
    at.switch_page("pages/compare.py").run()
    assert not at.exception
    at.button[0].click().run()                                # "Example: KL 1 -> KL 3"
    assert not at.exception
    html = " ".join(m.value for m in at.markdown)
    assert "Progressed: KL 1 → KL 3" in html


def test_tinted_xray_is_graded_not_rejected(engine):
    g = cv2.imread(os.path.join(ROOT, "samples", "kl4_severe.png"), 0)
    green = np.stack([g * .75, g * 1.0, g * .8], -1).clip(0, 255).astype(np.uint8)
    r = engine.analyse(png(green))
    assert r["status"] != "reject" and int(np.argmax(r["knees"][0]["probs"])) >= 3


def test_two_panels_with_divider_give_two_knees(engine):
    a = cv2.imread(os.path.join(ROOT, "samples", "kl1_doubtful.png"), 0)
    b = cv2.imread(os.path.join(ROOT, "samples", "kl4_severe.png"), 0)
    tint = lambda g: np.stack([g * .75, g * 1.0, g * .8], -1).clip(0, 255).astype(np.uint8)
    panel = np.hstack([tint(a), np.full((a.shape[0], 4, 3), 245, np.uint8), tint(b)])
    r = engine.analyse(png(panel))
    assert r["mode"] == "bilateral" and len(r["knees"]) == 2
    assert int(np.argmax(r["knees"][1]["probs"])) == 4


def test_exercise_cards_every_grade_and_language():
    import exercises
    for key in ["0", "1", "2", "3", "4", "implant"]:
        for lang in ["en", "hi", "mr"]:
            h = exercises.cards_html(key, lang)
            assert h.count("class='ex-card'") == len(exercises.PLAN[key]) and "<svg" in h
    assert "जांघ" in exercises.cards_html("2", "hi") and "मांडी" in exercises.cards_html("2", "mr")


def test_symptom_score_and_pdf_page(engine):
    import symptoms
    from report import build_report
    s = symptoms.summary({k: 2 for k, _ in symptoms.QUESTIONS}, [4])
    assert s["score"] == 12 and s["level"] == "Moderate symptoms" and "KL 4" in s["together"]
    assert "stronger than the X-ray" in symptoms.summary({k: 3 for k, _ in symptoms.QUESTIONS}, [0])["together"]
    r = engine.analyse(png(sample(4)))
    k = r["knees"][0]
    item = dict(label="Knee", grade="4", probs=k["probs"], gray=k["gray"], heat=engine.overlay(k["gray"], k["cam"]),
                severity=3.9, confidence_level="High confidence", range_text="", jsw=k["jsw"], hardware=False, knee_side=None)
    pdf = build_report([item], engine.info["classes"], engine.info["descriptions"], "test", symptoms=s)
    import re
    assert len(re.findall(rb"/Type\s*/Page[^s]", pdf)) == 3          # result, care guide, symptom page


def test_gauge_svg():
    from shared import gauge_svg
    g = gauge_svg(3.9, "#c62828")
    assert g.startswith("<svg") and "--a:85.5deg" in g


def test_story_and_splash():
    import story
    h = story.story_html()
    assert h.count("class='sline'") == len(story.STORY) and h.count("class='tl-step") == len(story.FEATURES)
    assert "<span class='w em'" in h and "id='story'" in h and "splash-knee" in story.SPLASH
