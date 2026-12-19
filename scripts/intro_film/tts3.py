import soundfile as sf, numpy as np
from kokoro_onnx import Kokoro
k = Kokoro("/home/claude/tts_models/kokoro-v1.0.onnx", "/home/claude/tts_models/voices-v1.0.bin")
LINES = [("d1", "One doctor says grade two, a mild problem."),
         ("d2", "Another says grade four, a severe problem."),
         ("d3", "Same X-ray. Two different answers."),
         ("ai", "Here, our model steps in."),
         ("l4", "It scans the X-ray, and gives one confident grade."),]
for name, line in LINES:
    x, sr = k.create(line, voice="am_michael", speed=0.97, lang="en-us")
    sf.write(f"vo/am_michael_{name}.wav", x, sr)
    w = int(0.02 * sr); env = np.array([np.abs(x[i:i + w]).max() for i in range(0, len(x) - w, w)]) > 0.02
    segs, st = [], None
    for i, v in enumerate(env):
        t = i * 0.02
        if v and st is None: st = t
        if not v and st is not None:
            if segs and st - segs[-1][1] < 0.12: segs[-1] = (segs[-1][0], t)
            else: segs.append((st, t))
            st = None
    if st is not None: segs.append((st, len(env) * 0.02))
    print(name, round(len(x) / sr, 2), [(round(a, 2), round(b, 2)) for a, b in segs])
