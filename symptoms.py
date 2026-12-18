"""A short symptom check in the style of WOMAC (pain, stiffness, function), simplified and unofficial.
Six questions, each 0 (none) to 4 (extreme), so 0-24 in total. Used next to the X-ray grade, because
doctors decide treatment from both: the X-ray and how much the knee hurts and limits daily life."""

QUESTIONS = [
    ("walk", "Pain when walking on flat ground"),
    ("stairs", "Pain going up or down stairs"),
    ("rest", "Pain at night or while resting"),
    ("stiff", "Stiffness after waking up in the morning"),
    ("chair", "Difficulty getting up from a chair"),
    ("daily", "Difficulty with daily tasks (bending, putting on socks, shopping)"),
]
ANSWERS = ["None", "Mild", "Moderate", "Severe", "Extreme"]
MAX = 4 * len(QUESTIONS)


def level(pct):
    """(name, colour) for a symptom score in percent."""
    if pct == 0:
        return "No symptoms", "#2e7d32"
    if pct <= 25:
        return "Mild symptoms", "#9e9d24"
    if pct <= 50:
        return "Moderate symptoms", "#f9a825"
    if pct <= 75:
        return "Severe symptoms", "#ef6c00"
    return "Very severe symptoms", "#c62828"


def together(pct, grades, implant=False):
    """One paragraph that reads the symptom score next to the X-ray result."""
    if implant and not grades:
        return ("This knee has been replaced. Pain or stiffness that does not settle, or that comes back months after "
                "surgery, should be checked by the surgeon.")
    if not grades:
        return "No KL grade was available to compare with."
    g = max(grades)
    xray = "advanced" if g >= 3 else "early" if g == 2 else "little or no"
    if g >= 3 and pct <= 25:
        return (f"The X-ray shows {xray} osteoarthritis (KL {g}), but the symptoms are mild. This is common: X-ray "
                "changes and pain do not always match. Staying active, strengthening the thigh muscles and regular "
                "check-ups are usually advised; treatment is guided by how the knee feels, not only by the X-ray.")
    if g <= 1 and pct > 25:
        return (f"The symptoms are stronger than the X-ray suggests (KL {g}, {xray} osteoarthritis). Pain can come from "
                "parts an X-ray does not show (cartilage, meniscus, ligaments, tendons) or from very early disease. "
                "A doctor's examination is advised; sometimes an MRI or other tests are needed.")
    if g >= 3 and pct > 50:
        return (f"Both the X-ray (KL {g}) and the symptoms point to advanced osteoarthritis that limits daily life. "
                "Please see an orthopaedic doctor to discuss the options: pain relief, injections, physiotherapy, "
                "walking aids or, if nothing else helps, knee replacement.")
    return (f"The X-ray (KL {g}) and the symptoms fit together reasonably well. Follow the care guide for this grade "
            "and keep track of the symptoms over time; a rising score is a reason to see the doctor sooner.")


def summary(answers, grades, implant=False):
    """answers: dict key -> index 0..4 for all six questions. Returns the dict used by the app and the PDF."""
    score = int(sum(answers[k] for k, _ in QUESTIONS))
    pct = 100 * score / MAX
    name, colour = level(pct)
    return dict(score=score, max=MAX, pct=pct, level=name, colour=colour,
                answers=[(q, ANSWERS[answers[k]]) for k, q in QUESTIONS],
                together=together(pct, grades, implant))
