"""Unit tests for the knee OA engine and PDF report.  Run with:  python -m pytest -q"""
import os
import sys

import cv2
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from knee_engine import KneeEngine  # noqa: E402
from report import build_report  # noqa: E402

SAMPLES = {"0": "kl0_normal.png", "1": "kl1_doubtful.png", "2": "kl2_minimal.png",
           "3": "kl3_moderate.png", "4": "kl4_severe.png"}


@pytest.fixture(scope="module")
def engine():
    return KneeEngine()


def sample_bytes(g):
    return open(os.path.join(ROOT, "samples", SAMPLES[g]), "rb").read()


def png(img):
    return cv2.imencode(".png", img)[1].tobytes()


def cartoon_face(colour=True):
    img = np.full((400, 400, 3), (200, 170, 230), np.uint8)
    cv2.ellipse(img, (200, 210), (140, 160), 0, 0, 360, (150, 200, 245), -1)
    for x in (145, 255):
        cv2.circle(img, (x, 175), 25, (255, 255, 255), -1)
        cv2.circle(img, (x, 180), 10, (0, 0, 0), -1)
    cv2.ellipse(img, (200, 270), (70, 40), 0, 20, 160, (0, 0, 160), 6)
    return img if colour else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


@pytest.mark.parametrize("grade", list(SAMPLES))
def test_samples_are_graded_correctly(engine, grade):
    r = engine.analyse(sample_bytes(grade))
    assert r["status"] == "ok" and r["mode"] == "single" and len(r["knees"]) == 1
    probs = r["knees"][0]["probs"]
    assert probs.shape == (5,) and abs(probs.sum() - 1) < 1e-5
    assert str(int(probs.argmax())) == grade


def test_gradcam_shape_and_range(engine):
    k = engine.analyse(sample_bytes("3"))["knees"][0]
    assert k["cam"].shape == (224, 224) and k["gray"].shape == (224, 224)
    assert 0 <= k["cam"].min() and k["cam"].max() <= 1.0 + 1e-6


@pytest.mark.parametrize("data,msg", [(b"", "could not be read"), (b"not an image" * 20, "could not be read")])
def test_bad_files_raise_clear_error(engine, data, msg):
    with pytest.raises(ValueError, match=msg):
        engine.analyse(data)


def test_tiny_image_rejected(engine):
    with pytest.raises(ValueError, match="too small"):
        engine.analyse(png(np.zeros((20, 20), np.uint8)))


@pytest.mark.parametrize("colour", [True, False])
def test_cartoon_face_is_not_a_knee(engine, colour):
    r = engine.analyse(png(cartoon_face(colour)))
    assert r["status"] == "reject" and r["knees"] == []


def test_random_noise_is_not_a_knee(engine):
    rng = np.random.default_rng(0)
    r = engine.analyse(png(rng.integers(0, 255, (300, 300), dtype=np.uint8)))
    assert r["status"] == "reject"


def test_force_grades_rejected_image(engine):
    r = engine.analyse(png(cartoon_face(False)), force=True)
    assert len(r["knees"]) == 1 and r["status"] == "reject"


def test_white_border_is_trimmed(engine):
    knee = cv2.imdecode(np.frombuffer(sample_bytes("2"), np.uint8), cv2.IMREAD_GRAYSCALE)
    framed = cv2.copyMakeBorder(knee, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255)
    r = engine.analyse(png(framed))
    assert r["status"] == "ok" and r["knees"][0]["box"][2] == knee.shape[1]


def test_bilateral_xray_gives_two_knees(engine):
    a = cv2.imdecode(np.frombuffer(sample_bytes("0"), np.uint8), cv2.IMREAD_GRAYSCALE)
    b = cv2.imdecode(np.frombuffer(sample_bytes("4"), np.uint8), cv2.IMREAD_GRAYSCALE)
    r = engine.analyse(png(np.hstack([a, np.full((a.shape[0], 40), 20, np.uint8), b])))
    assert r["mode"] == "bilateral" and len(r["knees"]) == 2
    left, right = (int(k["probs"].argmax()) for k in r["knees"])
    assert left <= 1 and right >= 3


def test_pdf_report(engine):
    k = engine.analyse(sample_bytes("3"))["knees"][0]
    item = dict(label="Knee", grade="3", probs=k["probs"], gray=k["gray"],
                heat=engine.overlay(k["gray"], k["cam"]), severity=3.0, confidence_level="High confidence")
    pdf = build_report([item], engine.info["classes"], engine.info["descriptions"], "test.png", engine.performance)
    assert pdf[:4] == b"%PDF" and len(pdf) > 10_000


def test_pdf_has_care_guide_for_every_grade(engine):
    from guidance import GUIDANCE
    k = engine.analyse(sample_bytes("2"))["knees"][0]
    for g in "01234":
        assert {"level", "meaning", "doctor", "exercise", "avoid"} <= set(GUIDANCE[g])
        probs = np.full(5, 0.05); probs[int(g)] = 0.8
        item = dict(label="Knee", grade=g, probs=probs, gray=k["gray"], heat=engine.overlay(k["gray"], k["cam"]),
                    severity=float(g), confidence_level="High confidence")
        pdf = build_report([item], engine.info["classes"], engine.info["descriptions"], "x.png", engine.performance)
        assert pdf[:4] == b"%PDF" and b"/Count 2" in pdf          # result page + care-guide page
