"""Knee exercise cards: simple drawn figures, how-to steps and repetitions, chosen by KL grade,
in English, Hindi or Marathi. General guidance for knee osteoarthritis, not a personal programme."""

# ------------------------------------------------------------------ small drawings (SVG, 120 x 84)
_FIG = "#1b64be"      # body
_LEG = "#f57c00"      # the leg that moves
_ARR = "#e53935"      # movement arrow


def _svg(body):
    return (f"<svg viewBox='0 0 120 84' xmlns='http://www.w3.org/2000/svg' class='ex-svg'>"
            f"<defs><marker id='ah' viewBox='0 0 10 10' refX='6' refY='5' markerWidth='5' markerHeight='5' orient='auto'>"
            f"<path d='M0,0 L10,5 L0,10 z' fill='{_ARR}'/></marker></defs>"
            f"<line x1='4' y1='78' x2='116' y2='78' stroke='#9fb3c8' stroke-width='2' stroke-linecap='round'/>"
            f"<g fill='none' stroke-linecap='round' stroke-linejoin='round'>{body}</g></svg>")


def _lying(extra_leg, still_leg="<polyline points='60,68 112,70' stroke='{f}' stroke-width='5'/>"):
    """A person lying on the back: head, body, one still leg and the moving leg."""
    return (f"<circle cx='16' cy='64' r='7' fill='{_FIG}' stroke='none'/>"
            f"<line x1='24' y1='66' x2='60' y2='68' stroke='{_FIG}' stroke-width='6'/>"
            + still_leg.format(f=_FIG) + extra_leg)


def _chair(x=18):
    return (f"<polyline points='{x},40 {x},78' stroke='#8d6e63' stroke-width='3'/>"
            f"<polyline points='{x},58 {x + 26},58 {x + 26},78' stroke='#8d6e63' stroke-width='3'/>")


DRAW = {
    "quad_set": _svg(_lying(
        f"<circle cx='86' cy='73' r='4' fill='#b0bec5' stroke='none'/>"
        f"<line x1='86' y1='52' x2='86' y2='62' stroke='{_ARR}' stroke-width='2.5' marker-end='url(#ah)'/>"
        f"<polyline points='60,68 112,70' stroke='{_LEG}' stroke-width='5'/>")),
    "slr": _svg(_lying(
        f"<polyline points='60,68 104,40' stroke='{_LEG}' stroke-width='5'/>"
        f"<path d='M108,62 Q114,50 108,42' stroke='{_ARR}' stroke-width='2.5' marker-end='url(#ah)'/>",
        "<polyline points='60,68 78,50 94,72' stroke='{f}' stroke-width='5'/>")),
    "heel_slide": _svg(_lying(
        f"<polyline points='60,68 80,48 96,74' stroke='{_LEG}' stroke-width='5'/>"
        f"<line x1='112' y1='82' x2='96' y2='82' stroke='{_ARR}' stroke-width='2.5' marker-end='url(#ah)'/>",
        "")),
    "seated_ext": _svg(_chair() +
        f"<circle cx='30' cy='18' r='7' fill='{_FIG}' stroke='none'/>"
        f"<line x1='30' y1='26' x2='32' y2='54' stroke='{_FIG}' stroke-width='6'/>"
        f"<polyline points='32,54 58,54 58,78' stroke='{_FIG}' stroke-width='5'/>"
        f"<polyline points='32,55 58,55 90,46' stroke='{_LEG}' stroke-width='5'/>"
        f"<path d='M74,72 Q92,68 94,54' stroke='{_ARR}' stroke-width='2.5' marker-end='url(#ah)'/>"),
    "mini_squat": _svg(_chair(88) +
        f"<circle cx='54' cy='14' r='7' fill='{_FIG}' stroke='none'/>"
        f"<line x1='54' y1='22' x2='50' y2='48' stroke='{_FIG}' stroke-width='6'/>"
        f"<polyline points='53,30 88,42' stroke='{_FIG}' stroke-width='4'/>"
        f"<polyline points='50,48 64,62 54,78' stroke='{_LEG}' stroke-width='5'/>"
        f"<line x1='30' y1='30' x2='30' y2='50' stroke='{_ARR}' stroke-width='2.5' marker-end='url(#ah)'/>"),
    "calf_raise": _svg(_chair(84) +
        f"<circle cx='54' cy='12' r='7' fill='{_FIG}' stroke='none'/>"
        f"<line x1='54' y1='20' x2='54' y2='46' stroke='{_FIG}' stroke-width='6'/>"
        f"<polyline points='54,28 84,42' stroke='{_FIG}' stroke-width='4'/>"
        f"<polyline points='54,46 54,70 60,76' stroke='{_LEG}' stroke-width='5'/>"
        f"<line x1='32' y1='60' x2='32' y2='38' stroke='{_ARR}' stroke-width='2.5' marker-end='url(#ah)'/>"),
    "sit_stand": _svg(_chair(14) +
        f"<circle cx='58' cy='14' r='7' fill='{_FIG}' stroke='none'/>"
        f"<line x1='56' y1='22' x2='48' y2='48' stroke='{_FIG}' stroke-width='6'/>"
        f"<polyline points='48,48 66,58 62,78' stroke='{_LEG}' stroke-width='5'/>"
        f"<path d='M86,64 Q94,44 84,26' stroke='{_ARR}' stroke-width='2.5' marker-end='url(#ah)'/>"),
    "walk": _svg(
        f"<circle cx='58' cy='12' r='7' fill='{_FIG}' stroke='none'/>"
        f"<line x1='58' y1='20' x2='56' y2='46' stroke='{_FIG}' stroke-width='6'/>"
        f"<polyline points='44,40 57,28 72,38' stroke='{_FIG}' stroke-width='4'/>"
        f"<polyline points='56,46 44,62 36,77' stroke='{_FIG}' stroke-width='5'/>"
        f"<polyline points='56,46 68,60 78,77' stroke='{_LEG}' stroke-width='5'/>"
        f"<line x1='86' y1='30' x2='108' y2='30' stroke='{_ARR}' stroke-width='2.5' marker-end='url(#ah)'/>"),
    "ankle_pump": _svg(_lying(
        f"<polyline points='60,68 108,70 114,60' stroke='{_LEG}' stroke-width='5'/>"
        f"<path d='M104,48 Q116,46 118,56' stroke='{_ARR}' stroke-width='2.5' marker-end='url(#ah)'/>",
        "")),
}

# ------------------------------------------------------------------ text (name, how, dose) per language
TEXT = {
    "en": {
        "quad_set": ("Thigh tightening", "Sit or lie with the leg straight (a small towel under the knee). Tighten the "
                     "front thigh muscle so the knee presses down. Hold 5 seconds, relax.", "10 times, 2-3 times a day"),
        "slr": ("Straight leg raise", "Lie on your back, other knee bent. Keep this leg straight and lift it to the "
                "height of the bent knee. Hold 3 seconds, lower slowly.", "10 times each leg"),
        "heel_slide": ("Heel slides", "Lie on your back. Slowly slide the heel towards you to bend the knee as far as "
                       "is comfortable, then slide it back.", "10 times, slowly"),
        "seated_ext": ("Seated knee straightening", "Sit on a firm chair. Straighten one knee until the leg is level, "
                       "hold 3 seconds, lower slowly.", "10 times each leg"),
        "mini_squat": ("Mini squat", "Hold the back of a chair. Bend both knees a little (about a quarter of the way), "
                       "keeping the knees over the toes, then stand up.", "10 times"),
        "calf_raise": ("Calf raises", "Hold the back of a chair. Rise up onto your toes, hold 2 seconds, lower slowly.",
                       "15 times"),
        "sit_stand": ("Sit to stand", "From a firm, high chair, stand up without using your hands if you can, then "
                      "sit down slowly. Use the armrests if needed.", "8-10 times"),
        "walk": ("Walking or cycling", "Walk on flat ground or ride a stationary cycle with light resistance. Water "
                 "walking is gentle on painful knees.", "20-30 minutes, most days"),
        "ankle_pump": ("Ankle pumps", "Lying or sitting, point the toes away, then pull them towards you. Keeps blood "
                       "flowing and the leg moving.", "20 times, every hour you rest"),
        "_title": "Exercises for this knee", "_for": "Chosen for", "_safe": (
            "Move slowly and only within a comfortable range. Mild ache that settles within a few hours is normal; "
            "stop if the pain is sharp or the knee swells, and ask a physiotherapist. General guidance, not a "
            "personal programme."),
        "_implant": "after knee replacement: only as advised by your surgeon or physiotherapist",
        "_lang": "Language follows the report language below.",
    },
    "hi": {
        "quad_set": ("जांघ कसना", "पैर सीधा रखकर बैठें या लेटें (घुटने के नीचे छोटा तौलिया)। जांघ की आगे वाली मांसपेशी कसें ताकि "
                     "घुटना नीचे दबे। 5 सेकंड रोकें, फिर ढीला छोड़ें।", "10 बार, दिन में 2-3 बार"),
        "slr": ("सीधा पैर उठाना", "पीठ के बल लेटें, दूसरा घुटना मोड़ें। यह पैर सीधा रखकर मुड़े घुटने की ऊँचाई तक उठाएँ। "
                "3 सेकंड रोकें, धीरे से नीचे करें।", "हर पैर 10 बार"),
        "heel_slide": ("एड़ी खिसकाना", "पीठ के बल लेटें। एड़ी को धीरे-धीरे अपनी ओर खिसकाकर घुटना आराम से जितना मुड़े उतना "
                       "मोड़ें, फिर वापस सीधा करें।", "10 बार, धीरे-धीरे"),
        "seated_ext": ("बैठकर घुटना सीधा करना", "मज़बूत कुर्सी पर बैठें। एक घुटना सीधा करें जब तक पैर सीधा न हो जाए, "
                       "3 सेकंड रोकें, धीरे से नीचे करें।", "हर पैर 10 बार"),
        "mini_squat": ("छोटा स्क्वाट", "कुर्सी की पीठ पकड़ें। दोनों घुटने थोड़ा सा मोड़ें (लगभग एक चौथाई), घुटने पंजों की "
                       "सीध में रखें, फिर सीधे खड़े हों।", "10 बार"),
        "calf_raise": ("पंजों पर उठना", "कुर्सी की पीठ पकड़ें। पंजों के बल ऊपर उठें, 2 सेकंड रोकें, धीरे से नीचे आएँ।",
                       "15 बार"),
        "sit_stand": ("बैठना-उठना", "मज़बूत, ऊँची कुर्सी से हो सके तो बिना हाथ लगाए खड़े हों, फिर धीरे से बैठें। ज़रूरत हो "
                      "तो हत्थे का सहारा लें।", "8-10 बार"),
        "walk": ("चलना या साइकिल", "समतल ज़मीन पर चलें या हल्के दबाव पर स्टेशनरी साइकिल चलाएँ। दर्द वाले घुटनों के लिए "
                 "पानी में चलना आसान है।", "20-30 मिनट, ज़्यादातर दिन"),
        "ankle_pump": ("टखना ऊपर-नीचे", "लेटे या बैठे हुए पंजे आगे की ओर तानें, फिर अपनी ओर खींचें। इससे खून का बहाव और "
                       "पैर की हरकत बनी रहती है।", "20 बार, आराम करते समय हर घंटे"),
        "_title": "इस घुटने के लिए व्यायाम", "_for": "किसके लिए", "_safe": (
            "धीरे-धीरे और सिर्फ़ आरामदायक हद तक करें। हल्का दर्द जो कुछ घंटों में ठीक हो जाए, सामान्य है; तेज़ दर्द हो या "
            "घुटना सूजे तो रुकें और फ़िज़ियोथेरेपिस्ट से पूछें। यह सामान्य सलाह है, व्यक्तिगत कार्यक्रम नहीं।"),
        "_implant": "घुटना बदलने के बाद: सिर्फ़ सर्जन या फ़िज़ियोथेरेपिस्ट की सलाह से",
        "_lang": "भाषा नीचे चुनी गई रिपोर्ट भाषा के अनुसार है।",
    },
    "mr": {
        "quad_set": ("मांडी घट्ट करणे", "पाय सरळ ठेवून बसा किंवा झोपा (गुडघ्याखाली छोटा टॉवेल). मांडीचा पुढचा स्नायू घट्ट करा "
                     "म्हणजे गुडघा खाली दाबला जाईल. 5 सेकंद थांबा, मग सैल सोडा.", "10 वेळा, दिवसातून 2-3 वेळा"),
        "slr": ("सरळ पाय उचलणे", "पाठीवर झोपा, दुसरा गुडघा वाकवा. हा पाय सरळ ठेवून वाकलेल्या गुडघ्याच्या उंचीपर्यंत उचला. "
                "3 सेकंद थांबा, हळूच खाली आणा.", "प्रत्येक पाय 10 वेळा"),
        "heel_slide": ("टाच सरकवणे", "पाठीवर झोपा. टाच हळूहळू स्वतःकडे सरकवून गुडघा आरामात जितका वाकेल तितका वाकवा, मग "
                       "परत सरळ करा.", "10 वेळा, हळूहळू"),
        "seated_ext": ("बसून गुडघा सरळ करणे", "मजबूत खुर्चीवर बसा. पाय सरळ होईपर्यंत एक गुडघा सरळ करा, 3 सेकंद थांबा, हळूच "
                       "खाली आणा.", "प्रत्येक पाय 10 वेळा"),
        "mini_squat": ("छोटा स्क्वॉट", "खुर्चीची पाठ धरा. दोन्ही गुडघे थोडेसे (सुमारे एक चतुर्थांश) वाकवा, गुडघे बोटांच्या "
                       "सरळ रेषेत ठेवा, मग सरळ उभे राहा.", "10 वेळा"),
        "calf_raise": ("चवड्यांवर उभे राहणे", "खुर्चीची पाठ धरा. चवड्यांवर वर उचला, 2 सेकंद थांबा, हळूच खाली या.",
                       "15 वेळा"),
        "sit_stand": ("बसणे-उठणे", "मजबूत, उंच खुर्चीवरून जमल्यास हात न लावता उभे राहा, मग हळूच बसा. गरज असल्यास हातांचा "
                      "आधार घ्या.", "8-10 वेळा"),
        "walk": ("चालणे किंवा सायकल", "सपाट जमिनीवर चाला किंवा हलक्या जोरावर स्थिर सायकल चालवा. दुखणाऱ्या गुडघ्यांसाठी "
                 "पाण्यात चालणे सोपे आहे.", "20-30 मिनिटे, बहुतेक दिवस"),
        "ankle_pump": ("घोटा वर-खाली", "झोपून किंवा बसून बोटे पुढे ताणा, मग स्वतःकडे ओढा. यामुळे रक्तप्रवाह आणि पायाची "
                       "हालचाल चालू राहते.", "20 वेळा, विश्रांती घेताना दर तासाला"),
        "_title": "या गुडघ्यासाठी व्यायाम", "_for": "कोणासाठी", "_safe": (
            "हळूहळू आणि फक्त आरामदायक मर्यादेपर्यंत करा. काही तासांत कमी होणारी हलकी दुखणी सामान्य आहे; तीव्र दुखणे किंवा "
            "गुडघ्याला सूज आल्यास थांबा आणि फिजिओथेरपिस्टला विचारा. हा सामान्य सल्ला आहे, वैयक्तिक कार्यक्रम नाही."),
        "_implant": "गुडघा बदलल्यानंतर: फक्त सर्जन किंवा फिजिओथेरपिस्टच्या सल्ल्यानुसार",
        "_lang": "भाषा खाली निवडलेल्या अहवालाच्या भाषेनुसार आहे.",
    },
}

# which exercises for which grade (gentler as the grade rises)
PLAN = {
    "0": ["walk", "mini_squat", "slr", "calf_raise", "seated_ext"],
    "1": ["walk", "mini_squat", "slr", "calf_raise", "seated_ext"],
    "2": ["quad_set", "slr", "seated_ext", "heel_slide", "mini_squat", "walk"],
    "3": ["quad_set", "slr", "seated_ext", "heel_slide", "sit_stand", "walk"],
    "4": ["quad_set", "heel_slide", "seated_ext", "ankle_pump", "walk"],
    "implant": ["ankle_pump", "quad_set", "heel_slide", "slr"],
}

LEVEL = {"0": "#2e7d32", "1": "#9e9d24", "2": "#f9a825", "3": "#ef6c00", "4": "#c62828", "implant": "#455a64"}


def cards_html(key, lang="en", label=""):
    """HTML for the exercise section. key: a KL grade '0'..'4' or 'implant'."""
    t = TEXT.get(lang, TEXT["en"])
    cards = ""
    for n, ex in enumerate(PLAN[key]):
        name, how, dose = t[ex]
        cards += (f"<div class='ex-card' style='animation-delay:{0.08 * n:.2f}s'>"
                  f"<div class='ex-pic'>{DRAW[ex]}</div><div class='ex-body'><div class='ex-name'>{name}</div>"
                  f"<div class='ex-how'>{how}</div><div class='ex-dose'>🔁 {dose}</div></div></div>")
    who = t["_implant"] if key == "implant" else f"KL {key}"
    return (f"<div class='ex-wrap'><div class='ex-head'><h4>🏃 {t['_title']}</h4>"
            f"<span class='ex-tag' style='background:{LEVEL[key]};color:{'#191919' if key in ('1', '2') else '#fff'}'>{t['_for']}: {who}{(' · ' + label) if label else ''}</span></div>"
            f"<div class='ex-grid'>{cards}</div><div class='ex-safe'>⚠️ {t['_safe']}</div>"
            f"<div class='muted' style='margin-top:6px;font-size:.8rem'>{t['_lang']}</div></div>")
