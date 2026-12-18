"""Knee exercise cards: animated figures, how-to steps and repetitions, chosen by KL grade,
in English, Hindi or Marathi. General guidance for knee osteoarthritis, not a personal programme."""

from figures import FIGURES as DRAW      # animated SVG figures (loop smoothly in the browser)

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
