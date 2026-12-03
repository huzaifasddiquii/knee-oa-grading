"""Smoke test of the Streamlit UI with Streamlit's built-in AppTest (no browser needed)."""
import os

from streamlit.testing.v1 import AppTest

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")


def test_app_starts_and_grades_a_sample():
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception
    at.button(key="s3").click().run()
    assert not at.exception
    html = " ".join(m.value for m in at.markdown)
    assert "Moderate osteoarthritis" in html
    assert "Ground truth for this sample is <b>KL 3</b> (correct)" in html
    assert "sure the grade is between KL 2 and KL 4" in html
