"""
Core logic of the Knee OA grading app, kept separate from the Streamlit UI so it can be unit-tested.

Pipeline for one uploaded image:
    decode -> knee check (colour) -> knee replacement check (metal implant) -> knee similarity check
    -> locate knee(s) (auto-crop / bilateral split) -> CLAHE pre-processing -> DenseNet121 with flip
    test-time augmentation -> temperature-calibrated probabilities -> Grad-CAM heatmap
    -> joint space width measurement.
A knee with a replacement is not graded (the KL scale no longer applies); the other knee of a
two-knee X-ray still is.
"""
import json
import os

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

import implant
import joint_space

APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(APP_DIR, "model")
MIN_SIDE = 64                 # smallest image side we accept (pixels)
COLOUR_LIMIT = 0.30           # mean HSV saturation above this = colour picture, not an X-ray


# ---------------------------------------------------------------- model
def build_model(name, img_size):
    """Rebuilds exactly the same network that was trained on Kaggle (Step 2 v2)."""
    imnet_mean = np.array([0.485, 0.456, 0.406]); imnet_std = np.array([0.229, 0.224, 0.225])
    backbones = {
        "ResNet50": (keras.applications.ResNet50, dict(mean=[103.939, 116.779, 123.68], variance=[1.0, 1.0, 1.0])),
        "DenseNet121": (keras.applications.DenseNet121, dict(mean=(255 * imnet_mean).tolist(), variance=((255 * imnet_std) ** 2).tolist())),
        "EfficientNetB0": (keras.applications.EfficientNetB0, None),
    }
    constructor, norm = backbones[name]
    augment = keras.Sequential([                      # inactive at prediction time, kept so weights line up
        layers.RandomFlip("horizontal"), layers.RandomRotation(10 / 360), layers.RandomZoom(0.1),
        layers.RandomTranslation(0.1, 0.1), layers.RandomBrightness(0.1, value_range=(0, 255)),
    ], name="augmentation")
    base = constructor(include_top=False, weights=None, input_shape=(img_size, img_size, 3))
    inputs = keras.Input(shape=(img_size, img_size, 3), name="xray")
    x = augment(inputs)
    if norm is not None:
        x = layers.Normalization(mean=norm["mean"], variance=norm["variance"], name="scaling")(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.3, name="dropout")(x)
    outputs = layers.Dense(5, activation="softmax", name="kl_grade")(x)
    return keras.Model(inputs, outputs)


class KneeEngine:
    def __init__(self, model_dir=MODEL_DIR):
        self.info = json.load(open(os.path.join(model_dir, "model_info.json")))
        self.size = self.info["img_size"]
        model = build_model(self.info["model_name"], self.size)
        npz = np.load(os.path.join(model_dir, "knee_oa_weights_fp16.npz"))
        model.set_weights([npz[k].astype(np.float32) for k in sorted(npz.files)])
        self.model = model
        self.backbone = [l for l in model.layers if isinstance(l, keras.Model) and l.name != "augmentation"][0]
        names = [l.name for l in model.layers]
        self.scaling = model.get_layer("scaling") if "scaling" in names else None
        self.gap, self.head = model.get_layer("gap"), model.get_layer("kl_grade")
        c = self.info["clahe"]
        self.clahe = cv2.createCLAHE(clipLimit=c["clip_limit"], tileGridSize=tuple(c["tile_grid"]))

        perf_path = os.path.join(model_dir, "performance.json")
        self.performance = json.load(open(perf_path)) if os.path.exists(perf_path) else None
        self.temperature = float(self.performance["temperature"]) if self.performance else 1.0

        self.ood = None
        ood_path = os.path.join(model_dir, "ood_stats.npz")
        if os.path.exists(ood_path):
            s = np.load(ood_path)
            layer = str(s["layer"])
            if layer in [l.name for l in self.backbone.layers]:
                self.ood = dict(model=keras.Model(self.backbone.input, self.backbone.get_layer(layer).output),
                                mean=s["mean"], precision=s["precision"],
                                warn=float(s["warn"]), reject=float(s["reject"]))

    # ------------------------------------------------------------ image helpers
    @staticmethod
    def decode(file_bytes):
        """Bytes -> (grayscale uint8 image, mean colour saturation). Raises ValueError on bad input."""
        arr = np.frombuffer(file_bytes, np.uint8)
        colour = cv2.imdecode(arr, cv2.IMREAD_COLOR) if arr.size else None
        if colour is None:
            raise ValueError("This file could not be read as an image. It may be empty or damaged; "
                             "please try another JPG or PNG.")
        if min(colour.shape[:2]) < MIN_SIDE:
            raise ValueError(f"This image is too small ({colour.shape[1]}×{colour.shape[0]} px). "
                             f"Please upload an X-ray of at least {MIN_SIDE}×{MIN_SIDE} px.")
        sat = float(cv2.cvtColor(colour, cv2.COLOR_BGR2HSV)[:, :, 1].mean() / 255)
        gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        return gray, sat

    @staticmethod
    def trim_borders(gray, tol=6):
        """Remove flat borders (black/white frames, screenshot margins). Returns (crop, x0, y0)."""
        m = gray.astype(np.float32)
        r, c = np.where(m.std(1) > tol)[0], np.where(m.std(0) > tol)[0]
        if len(r) < 20 or len(c) < 20:
            return gray, 0, 0
        return gray[r[0]:r[-1] + 1, c[0]:c[-1] + 1], int(c[0]), int(r[0])

    # ------------------------------------------------------------ internet-photo clean-up
    @staticmethod
    def blockiness(gray):
        """How strongly the 8x8 JPEG blocks show (about 1.0 = none, above 1.45 = heavy compression)."""
        g = gray.astype(np.float32)
        dx, dy = np.abs(np.diff(g, axis=1)), np.abs(np.diff(g, axis=0))
        return float((dx[:, 7::8].mean() + dy[7::8, :].mean()) / 2 / ((dx.mean() + dy.mean()) / 2 + 1e-6))

    @staticmethod
    def border_glow(gray):
        """Border brightness minus the median brightness: X-rays have dark borders, negatives bright ones."""
        g = cv2.resize(gray, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32)
        b = 11
        ring = np.concatenate([g[:b].ravel(), g[-b:].ravel(), g[:, :b].ravel(), g[:, -b:].ravel()])
        return float(ring.mean() - np.median(g))

    def clean_up(self, gray):
        """Fixes two common problems of X-rays downloaded from the internet or sent on WhatsApp:
        heavy JPEG compression (blocky) and negative (inverted) pictures. Returns (gray, notes)."""
        notes = []
        if self.blockiness(gray) > 1.45:
            gray = cv2.bilateralFilter(cv2.GaussianBlur(gray, (3, 3), 0.8), 5, 20, 5)
            notes.append("compressed")
        glow = self.border_glow(gray)
        if glow > 20:
            inv = 255 - gray
            if glow > 45 or self.similarity([inv])[0] <= self.similarity([gray])[0]:
                gray = inv
                notes.append("inverted")
        return gray, notes

    def model_input(self, gray):
        """Exactly the training pre-processing: resize to 224 (INTER_AREA) + CLAHE."""
        g = self.clahe.apply(cv2.resize(gray, (self.size, self.size), interpolation=cv2.INTER_AREA))
        return g, np.stack([g] * 3, axis=-1).astype("float32")

    def _scale(self, x):
        return self.scaling(x) if self.scaling is not None else x

    # ------------------------------------------------------------ knee similarity (out-of-distribution) check
    def similarity(self, grays):
        """Mahalanobis distance of each image from the training knee X-rays (lower = more knee-like)."""
        if self.ood is None:
            return np.zeros(len(grays))
        batch = []
        for g in grays:
            g = cv2.resize(g, (self.size, self.size), interpolation=cv2.INTER_AREA)
            g = cv2.createCLAHE(2.0, (8, 8)).apply(cv2.equalizeHist(g))
            batch.append(np.stack([g] * 3, axis=-1))
        scores = []
        for i in range(0, len(batch), 4):
            chunk = np.asarray(batch[i:i + 4], np.float32)
            n = len(chunk)
            if n < 4:                                   # fixed batch shape -> the compiled graph is reused
                chunk = np.concatenate([chunk, np.zeros((4 - n, *chunk.shape[1:]), np.float32)])
            f = self._ood_features(tf.convert_to_tensor(chunk)).numpy()[:n] - self.ood["mean"]
            scores.append(np.sqrt(np.einsum("ij,jk,ik->i", f, self.ood["precision"], f)))
        return np.concatenate(scores)

    @tf.function(reduce_retracing=True)
    def _ood_features(self, x):
        return tf.reduce_mean(self.ood["model"](self._scale(x), training=False), axis=(1, 2))

    def status_of(self, score):
        if self.ood is None or score <= self.ood["warn"]:
            return "ok"
        return "warn" if score <= self.ood["reject"] else "reject"

    def _best_square(self, region):
        """Slide square windows over a region and return (x, y, side, score) of the most knee-like one."""
        h, w = region.shape
        base = min(h, w)

        def positions(length, s, step):
            p = list(range(0, length - s + 1, step))
            if p[-1] != length - s:
                p.append(length - s)          # always include the far edge
            return p

        # coarse pass: 3 window sizes, half-window steps (few windows = fast on a CPU)
        boxes = []
        for frac in (1.0, 0.75, 0.55):
            s = int(base * frac)
            if s < MIN_SIDE:
                continue
            step = max(8, s // 2)
            boxes += [(x, y, s) for y in positions(h, s, step) for x in positions(w, s, step)]
        if not boxes:
            return None
        scores = self.similarity([region[y:y + s, x:x + s] for x, y, s in boxes])
        bx, by, bs = boxes[int(np.argmin(scores))]
        best = (bx, by, bs, float(scores.min()))

        # fine pass: nudge the best window around (position and size)
        fine = []
        for ds in (0.9, 1.0, 1.1):
            s = int(min(base, max(MIN_SIDE, bs * ds)))
            for dx, dy in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
                if True:
                    x = int(np.clip(bx + (bs - s) // 2 + dx * s // 6, 0, w - s))
                    y = int(np.clip(by + (bs - s) // 2 + dy * s // 6, 0, h - s))
                    if (x, y, s) != (bx, by, bs):
                        fine.append((x, y, s))
        fine = list(dict.fromkeys(fine))
        if fine:
            fs = self.similarity([region[y:y + s, x:x + s] for x, y, s in fine])
            i = int(np.argmin(fs))
            if fs[i] < best[3]:
                best = (*fine[i], float(fs[i]))
        return best

    @staticmethod
    def split_column(g):
        """Where to cut a wide picture into two: a divider line between two X-ray panels if there is one
        (a bright or dark vertical strip in the middle part), otherwise the middle."""
        h, w = g.shape
        col = cv2.GaussianBlur(g.astype(np.float32).mean(0)[None], (1, 3), 0)[0]
        lo, hi = int(w * 0.35), int(w * 0.65)
        best, best_d = w // 2, 0.0
        for x in range(lo, hi):
            side = np.r_[col[max(0, x - 14):max(0, x - 5)], col[x + 6:x + 15]].mean()
            d = abs(col[x] - side)
            if d > best_d and g[:, x].std() < 40:
                best, best_d = x, d
        return best if best_d > 35 else w // 2

    def locate_knees(self, gray):
        """Find the knee(s) in an upload.
        Returns dict(mode, knees=[dict(box=(x, y, w, h), score, status, label)], whole_score).
        mode: "single" (used as is), "crop" (auto-cropped), "bilateral" (two knees) or "reject"."""
        g, x0, y0 = self.trim_borders(gray)
        h, w = g.shape
        whole = float(self.similarity([g])[0])
        square_ish = 0.75 <= w / h <= 1.33

        # two knees side by side (bilateral AP view)? Checked first for landscape images, because two knees
        # next to each other can look knee-like as a whole. Accepted only if BOTH halves contain a knee
        # that looks more knee-like than the whole picture.
        if w / h >= 1.15:
            cut = self.split_column(g)
            halves = [(0, g[:, :cut]), (cut, g[:, cut:])]
            found = []
            for hx, half in halves:
                best = self._best_square(half)
                if best is not None and self.status_of(best[3]) != "reject":
                    found.append(dict(box=(x0 + hx + best[0], y0 + best[1], best[2], best[2]), score=best[3],
                                      status=self.status_of(best[3])))
            if len(found) == 2:
                both_ok = all(f["status"] == "ok" for f in found)
                clear = (both_ok and (self.status_of(whole) != "ok" or max(f["score"] for f in found) < whole)) or \
                        (not both_ok and self.status_of(whole) != "ok" and max(f["score"] for f in found) < whole - 2)
                if clear:
                    found[0]["label"] = "Knee on the left of the image"
                    found[1]["label"] = "Knee on the right of the image"
                    return dict(mode="bilateral", whole_score=whole, knees=found)

        if square_ish and self.status_of(whole) == "ok":
            return dict(mode="single", whole_score=whole,
                        knees=[dict(box=(x0, y0, w, h), score=whole, status="ok", label="Knee")])

        if square_ish and self.status_of(whole) == "warn":
            # already a knee-sized picture that is a bit unusual: grade it as is (cropping a real
            # knee crop would change the input compared with training), but flag it.
            return dict(mode="single", whole_score=whole,
                        knees=[dict(box=(x0, y0, w, h), score=whole, status="warn", label="Knee")])
        best = self._best_square(g)
        if best is not None and self.status_of(best[3]) == "ok":
            return dict(mode="crop", whole_score=whole,
                        knees=[dict(box=(x0 + best[0], y0 + best[1], best[2], best[2]), score=best[3],
                                    status="ok", label="Knee (auto-cropped)")])
        if best is not None and self.status_of(best[3]) == "warn":
            # a knee, but a somewhat unusual picture (photo of a screen, tinted, markers): grade it and flag it
            return dict(mode="crop", whole_score=whole,
                        knees=[dict(box=(x0 + best[0], y0 + best[1], best[2], best[2]), score=best[3],
                                    status="warn", label="Knee (auto-cropped)")])
        return dict(mode="reject", whole_score=whole, knees=[])

    # ------------------------------------------------------------ prediction
    def predict(self, img_rgb):
        """Flip test-time augmentation + temperature scaling. Grad-CAM is computed on the original view."""
        x = tf.convert_to_tensor(img_rgb[None])
        with tf.GradientTape() as tape:
            fmap = self.backbone(self._scale(x), training=False)
            tape.watch(fmap)
            p_orig = self.head(self.gap(fmap))
            cls = int(tf.argmax(p_orig[0]))
            score = p_orig[:, cls]
        grads = tape.gradient(score, fmap)
        weights = tf.reduce_mean(grads, axis=(1, 2))
        cam = tf.nn.relu(tf.reduce_sum(fmap[0] * weights[0], axis=-1)).numpy()
        cam = cv2.resize(cam / (cam.max() + 1e-8), (self.size, self.size))

        p_flip = self.head(self.gap(self.backbone(self._scale(tf.reverse(x, axis=[2])), training=False)))
        p = (p_orig.numpy()[0] + p_flip.numpy()[0]) / 2
        logits = np.log(p + 1e-12) / self.temperature
        probs = np.exp(logits - logits.max())
        return probs / probs.sum(), cam

    @staticmethod
    def overlay(gray, cam, alpha=0.4):
        heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)[:, :, ::-1]
        return np.uint8((1 - alpha) * np.stack([gray] * 3, axis=-1) + alpha * heat)

    # ------------------------------------------------------------ knee replacement check
    @staticmethod
    def _metal_free(region, mask):
        """The region with its metal painted over by the surrounding bone (to compare it with knee X-rays)."""
        return cv2.inpaint(region, cv2.dilate(mask, np.ones((7, 7), np.uint8)), 5, cv2.INPAINT_TELEA)

    def _is_replacement(self, d, region):
        """Metal at the joint AND, once the metal is painted out, the picture looks like a knee X-ray
        (so bright flat shapes in a drawing or a photo are not mistaken for an implant)."""
        if not (d["found"] and d["kind"] in ("total", "partial")):
            return False
        if self.ood is None:
            return True
        return self.status_of(float(self.similarity([self._metal_free(region, d["mask"])])[0])) != "reject"

    def _implant_entry(self, gray, box, label, d):
        x, y, w, h = box
        crop = gray[y:y + h, x:x + w]
        s = 448 / max(crop.shape)
        small = cv2.resize(crop, (max(1, round(crop.shape[1] * s)), max(1, round(crop.shape[0] * s))), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(d["mask"], (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
        return dict(box=box, label=label, status="ok", probs=None, cam=None,
                    implant=dict(kind=d["kind"], side=d["side"], area=d["area"]),
                    original=small, outlined=implant.outline(small, mask))

    def find_replacements(self, gray):
        """Knee-replacement layout of an upload, or None if there is no replacement.
        Handles one knee, or two knees side by side where one or both have been replaced."""
        g, x0, y0 = self.trim_borders(gray)
        h, w = g.shape
        whole = implant.detect(g)
        if w / h >= 1.15:
            # two knees side by side? A replacement of ONE knee leaves no metal on the centre line
            centre = whole["mask"][:, int(0.47 * w):int(0.53 * w)] if whole["mask"] is not None else None
            if centre is None or (centre > 0).mean() < 0.01:
                halves = [(0, g[:, : w // 2]), (w // 2, g[:, w // 2:])]
                found = [implant.detect(half) for _, half in halves]
                replaced = [self._is_replacement(d, half) for d, (_, half) in zip(found, halves)]
                if any(replaced):
                    knees = []
                    for (hx, half), d, rep, lab in zip(halves, found, replaced, ("Knee on the left of the image", "Knee on the right of the image")):
                        if rep:
                            knees.append(self._implant_entry(gray, (x0 + hx, y0, half.shape[1], h), lab, d))
                        else:
                            best = self._best_square(half)
                            if best is not None and self.status_of(best[3]) != "reject":
                                knees.append(dict(box=(x0 + hx + best[0], y0 + best[1], best[2], best[2]), score=best[3],
                                                  status=self.status_of(best[3]), label=lab))
                    return dict(mode="bilateral" if len(knees) == 2 else "single", whole_score=None, knees=knees)
        if self._is_replacement(whole, g):
            return dict(mode="single", whole_score=None,
                        knees=[self._implant_entry(gray, (x0, y0, w, h), "Knee", whole)])
        return None

    # ------------------------------------------------------------ full analysis of one upload
    def analyse(self, file_bytes, force=False):
        """Returns dict(status, reason, mode, whole_score, knees=[...], gray).
        Graded knees carry probs, cam, gray, original, jsw (joint space) and hardware (screws/plates seen);
        replaced knees carry implant (kind, side) and outlined instead of probs.
        status: "ok", "warn" or "reject". With force=True a rejected image is graded as a whole."""
        gray, sat = self.decode(file_bytes)
        # Colour is NOT a reason to refuse: X-rays are often shown green, blue or sepia (screens, phone photos,
        # websites). The picture is graded in grey; only the knee check decides whether it is a knee X-ray.
        colour_pic = sat > COLOUR_LIMIT
        gray, notes = self.clean_up(gray)
        if sat > 0.08:
            notes.append("coloured")
        loc = self.find_replacements(gray)
        if loc is None:
            loc = self.locate_knees(gray)
        if loc["mode"] == "reject":
            if not force:
                why = ("it is a <b>colour picture</b> whose shapes do not look like a knee X-ray" if colour_pic else
                       "its patterns are very different from the <b>knee X-rays the model was trained on</b>")
                return dict(status="reject", mode="reject", whole_score=loc["whole_score"], knees=[], gray=gray,
                            reason=why, fixes=notes)
            g, x0, y0 = self.trim_borders(gray)
            loc["knees"] = [dict(box=(x0, y0, g.shape[1], g.shape[0]), score=loc["whole_score"],
                                 status="reject", label="Whole image (forced)")]
        for k in loc["knees"]:
            if "implant" in k:
                continue
            x, y, w, h = k["box"]
            crop = gray[y:y + h, x:x + w]
            metal = implant.detect(crop)
            k["hardware"] = metal["found"] and metal["kind"] == "hardware"
            k["original"] = cv2.resize(crop, (self.size, self.size), interpolation=cv2.INTER_AREA)
            k["gray"], rgb = self.model_input(crop)
            k["probs"], k["cam"] = self.predict(rgb)
            k["jsw"] = joint_space.measure(k["gray"])
        worst = "ok" if all(k["status"] == "ok" for k in loc["knees"]) else (
            "reject" if any(k["status"] == "reject" for k in loc["knees"]) else "warn")
        return dict(status=worst, reason="", gray=gray, fixes=notes, **loc)
