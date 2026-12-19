import sys, soundfile as sf
from kokoro_onnx import Kokoro
k = Kokoro("/home/claude/tts_models/kokoro-v1.0.onnx", "/home/claude/tts_models/voices-v1.0.bin")
LINES = [
    ("l1", "This is Ravi. His knee hurts, every single day."),
    ("l2", "Inside, the cartilage cushion wears away."),
    ("l3", "Two doctors, one X-ray. Grade two... or grade four?"),
    ("l4", "Our AI model solves this problem, with one clear grade."),
    ("l5", "Let's explore. Swipe up."),
]
voice, speed = sys.argv[1], float(sys.argv[2])
for name, line in LINES:
    samples, sr = k.create(line, voice=voice, speed=speed, lang="en-us")
    sf.write(f"/home/claude/film2/vo/{voice}_{name}.wav", samples, sr)
    print(voice, name, round(len(samples) / sr, 2), "s")
