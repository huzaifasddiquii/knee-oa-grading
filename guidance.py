"""
Patient-friendly guidance for each Kellgren-Lawrence (KL) grade, printed in the PDF report.

Based on the core recommendations shared by major knee osteoarthritis guidelines:
ACR/Arthritis Foundation 2019, OARSI 2019 and NICE NG226 (2022): education and self-management,
therapeutic exercise, and weight loss for people who are overweight, with medicines, injections,
walking aids and surgery added by a doctor when needed. General information only, not personal advice.
"""

SOURCES = ("Based on: ACR/Arthritis Foundation guideline (2019), OARSI guideline for non-surgical "
           "management of knee OA (2019), NICE guideline NG226 Osteoarthritis (2022).")

DISCLAIMER = ("This is general health information linked to an AI estimate of the X-ray, not a diagnosis or a "
              "personal treatment plan. Please confirm the grade with a doctor and ask your doctor or "
              "physiotherapist before starting new exercises, diets, supplements or medicines, especially if "
              "you have other health conditions.")

# shared advice, repeated where it applies so every page stands on its own
EAT_COMMON = [
    "A balanced, Mediterranean-style plate: vegetables, fruits, dal and other pulses, whole grains "
    "(brown rice, millets, whole-wheat roti), nuts and seeds.",
    "Omega-3 rich foods a few times a week: oily fish (sardine, mackerel, salmon) or walnuts, flaxseed "
    "and chia seeds for vegetarians.",
    "Calcium and vitamin D for bone health: milk, curd, paneer or fortified foods, plus some safe sunlight.",
    "Plenty of water; tea or coffee in moderation.",
]
LIMIT_COMMON = [
    "Sugary drinks and sweets, deep-fried snacks, processed and red meat, and very salty food: they add "
    "weight and are linked to more inflammation.",
    "Alcohol and smoking.",
]

GUIDANCE = {
    "0": dict(
        level="No osteoarthritis",
        meaning=("The X-ray shows a healthy-looking knee joint with no signs of osteoarthritis: the joint space "
                 "is normal and there are no bony spurs. If the knee still hurts, the cause is usually something "
                 "the X-ray cannot show well, such as a muscle, ligament, tendon or meniscus problem."),
        doctor=[
            "No treatment is needed for osteoarthritis.",
            "If you have pain, swelling or a locking / giving-way knee, see a doctor or physiotherapist to "
            "find the cause (an MRI or a clinical examination may be needed).",
            "Keep your knees healthy for the future: a healthy weight and strong thigh muscles are the best "
            "protection against osteoarthritis later in life.",
        ],
        exercise=[
            "Stay active: at least 150 minutes a week of brisk walking, cycling, swimming or sports you enjoy.",
            "Strengthen the thigh (quadriceps) and hip muscles 2-3 times a week: squats to a chair, step-ups, "
            "straight-leg raises.",
            "Warm up before sport and build up training gradually.",
        ],
        avoid=[
            "Sudden big jumps in training load and sports without warming up.",
            "Gaining excess weight: every extra kilo adds several kilos of load on the knee when walking.",
        ] + LIMIT_COMMON,
    ),
    "1": dict(
        level="Doubtful / very early changes",
        meaning=("There may be very early, uncertain changes: possible slight narrowing of the joint space or a "
                 "tiny bony spur. Many people at this stage have no symptoms, and doctors often disagree whether "
                 "this is osteoarthritis at all. It is the best time to act, because lifestyle changes work best early."),
        doctor=[
            "Usually no medicines are needed; a doctor may simply advise exercise and weight control.",
            "If the knee is painful, a physiotherapist can give you a simple strengthening programme.",
            "If you are overweight, losing even 5-10% of your body weight reduces knee load and pain.",
            "A repeat assessment is only needed if symptoms appear or get worse.",
        ],
        exercise=[
            "Thigh and hip strengthening 2-3 times a week: straight-leg raises, mini-squats, step-ups, "
            "side-lying leg lifts.",
            "Low-impact cardio most days: walking, cycling, swimming or water walking (aim for 150 minutes a week).",
            "Yoga or tai chi for balance and flexibility.",
        ],
        avoid=[
            "Long periods of sitting without moving; get up and walk a little every 30-60 minutes.",
            "Repeated deep squatting or kneeling for long periods if it causes pain.",
        ] + LIMIT_COMMON,
    ),
    "2": dict(
        level="Mild osteoarthritis",
        meaning=("Osteoarthritis is definitely present but mild: small bony spurs (osteophytes) are seen and the "
                 "joint space may be slightly narrowed. You may feel some pain or stiffness after activity or "
                 "rest. With regular exercise and weight control most people at this stage stay active and "
                 "manage well for many years."),
        doctor=[
            "See a doctor (general physician, orthopaedic doctor or rheumatologist) to confirm the diagnosis "
            "and make a plan.",
            "The core treatment is a structured exercise programme, ideally guided by a physiotherapist, plus "
            "weight loss if you are overweight (5-10% of body weight helps; more helps more).",
            "For pain, doctors commonly suggest a pain-relief gel (topical NSAID) on the knee first; take "
            "tablets only as prescribed.",
            "Heat or cold packs can ease pain and stiffness.",
        ],
        exercise=[
            "Strengthening exercises 2-3 times a week (straight-leg raises, wall sits, step-ups, resistance "
            "band leg presses).",
            "Low-impact aerobic exercise: walking, cycling, swimming or water exercise, building up to 150 "
            "minutes a week.",
            "Gentle range-of-motion and stretching every day; tai chi or yoga.",
            "Some soreness when you start is normal; it should settle within a day. Keep going regularly.",
        ],
        avoid=[
            "High-impact activities that cause pain (jumping, running on hard surfaces) and long periods of "
            "deep squatting, kneeling or sitting cross-legged.",
            "Complete rest: inactivity weakens the muscles that protect the knee.",
            "Supplements such as glucosamine or chondroitin as a replacement for exercise; evidence that they "
            "work is weak.",
        ] + LIMIT_COMMON,
    ),
    "3": dict(
        level="Moderate osteoarthritis",
        meaning=("Osteoarthritis is clearly established: the joint space is definitely narrowed, there are several "
                 "bony spurs and some hardening of the bone (sclerosis). Pain, stiffness and difficulty with "
                 "stairs or long walks are common. It is not an emergency, but it needs a proper treatment plan "
                 "to slow the damage and keep you moving."),
        doctor=[
            "Consult an orthopaedic doctor or rheumatologist for a treatment plan.",
            "Physiotherapy with a supervised exercise programme is the most important treatment.",
            "Weight loss if overweight: losing about 10% of body weight can noticeably reduce pain and improve function.",
            "Your doctor may add pain-relief gels or tablets, and for painful flares a steroid injection into the "
            "knee; use medicines only as prescribed (anti-inflammatory tablets can affect the stomach, kidneys and heart).",
            "A knee brace, supportive footwear or a walking stick (held in the hand opposite the painful knee) "
            "can reduce load and pain.",
        ],
        exercise=[
            "Daily, gentle, low-impact movement: walking in shorter sessions, a stationary cycle, swimming or "
            "water exercise.",
            "Strengthening 2-3 times a week as taught by a physiotherapist (seated knee extensions, straight-leg "
            "raises, mini-squats with support).",
            "Balance training and tai chi to prevent falls.",
            "Pace yourself: spread activities through the day and rest between them.",
        ],
        avoid=[
            "Jumping, running, heavy squats and lifting very heavy loads.",
            "Floor sitting, cross-legged sitting and squat (Indian-style) toilets; a raised seat or western "
            "toilet is easier on the knee.",
            "Climbing many stairs when avoidable; use the rail and take one step at a time.",
            "Self-medicating with painkillers for long periods without a doctor's advice.",
        ] + LIMIT_COMMON,
    ),
    "4": dict(
        level="Severe osteoarthritis",
        meaning=("This is advanced osteoarthritis: the joint space is very narrow or gone ('bone on bone'), with "
                 "large bony spurs and possible deformity of the knee (for example bow legs). Pain is often present "
                 "even at rest and daily activities can be hard. It is important to see a specialist; good "
                 "treatment, including surgery when needed, can greatly improve quality of life."),
        doctor=[
            "See an orthopaedic surgeon. If pain and function stay poor despite other treatments, a knee "
            "replacement (total or partial) is a common and effective option to discuss.",
            "Keep doing physiotherapy: stronger muscles before surgery lead to faster recovery after it.",
            "Your doctor may prescribe pain medicines or injections to manage symptoms; follow the prescription.",
            "Use a walking stick, knee brace or walker if advised, to walk safely and prevent falls.",
            "Weight loss before surgery lowers the risk of complications.",
        ],
        exercise=[
            "Gentle movement within your pain limits: short walks, a stationary cycle, water exercise.",
            "Seated or lying exercises shown by a physiotherapist: ankle pumps, quadriceps squeezes, "
            "straight-leg raises.",
            "Avoid sitting still all day; short, frequent activity is better than one long session.",
        ],
        avoid=[
            "Any high-impact activity, deep squatting, kneeling, floor sitting and squat toilets.",
            "Walking long distances without a support if it causes severe pain or makes you unsteady.",
            "Delaying a specialist visit; long-standing severe arthritis can weaken muscles and make recovery harder.",
            "Long-term painkillers without medical supervision.",
        ] + LIMIT_COMMON,
    ),
}

URGENT = ("See a doctor urgently if the knee becomes suddenly hot, red and very swollen, if you have fever, "
          "if you cannot put weight on the leg, or after a fall or injury.")

# ---------------------------------------------------------------- knee replacement (implant found on the X-ray)
IMPLANT = dict(
    level={"total": "Total knee replacement", "partial": "Partial (unicompartmental) knee replacement"},
    meaning={
        "total": ("The X-ray shows a metal knee replacement covering both halves of the joint. During this "
                  "operation the worn joint surfaces are removed and replaced by metal and plastic parts, so the "
                  "KL osteoarthritis grade no longer applies to this knee. What matters now is whether the "
                  "implant stays well fixed and correctly aligned, which your surgeon checks on follow-up X-rays."),
        "partial": ("The X-ray shows a metal implant on one half of the knee joint only: a partial "
                    "(unicompartmental) knee replacement, where just the most worn compartment is replaced. The "
                    "replaced half can no longer be graded on the KL scale. The other, natural half of the knee "
                    "can still wear over time, which your surgeon follows on later X-rays."),
    },
    doctor=[
        "Keep your follow-up visits with the orthopaedic surgeon; follow-up X-rays check that the implant is "
        "well fixed and has not loosened or moved.",
        "Complete the physiotherapy programme after surgery: it restores bending, strength and walking.",
        "Tell every doctor and dentist that you have a joint replacement, especially before any procedure; "
        "some may advise antibiotics.",
        "Take pain medicines and blood thinners only as prescribed in the weeks after surgery.",
    ],
    exercise=[
        "Daily exercises taught by your physiotherapist: knee bending and straightening, quadriceps "
        "squeezes, straight-leg raises.",
        "Walking every day, increasing the distance step by step; later cycling and swimming are good.",
        "Low-impact activities for life: walking, cycling, swimming, golf and dancing are usually fine.",
    ],
    avoid=[
        "High-impact sports (running, jumping, contact sports) unless your surgeon says otherwise.",
        "Kneeling, deep squatting and floor sitting soon after surgery; ask your surgeon when they are safe.",
        "Gaining weight: extra weight increases wear of the implant.",
        "Falls: remove loose rugs, use good lighting and a rail on the stairs.",
    ],
    urgent=("Contact your surgeon urgently if the knee becomes red, hot or more swollen, if a wound leaks, "
            "if you have fever, new severe pain, a feeling that the knee is unstable, or calf pain and swelling."),
)

HARDWARE_NOTE = ("Metal screws, a plate or wires were found on the X-ray, usually from earlier surgery such as "
                 "fracture fixation or an osteotomy. The knee was still graded, but metal can hide parts of "
                 "the joint, so a doctor should confirm the grade.")
