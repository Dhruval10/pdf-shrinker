"""
Passport / ID photo maker.

Pipeline: load + EXIF-orient -> detect face (OpenCV Haar) -> level the eyes ->
segment the person (U^2-Net-p, ONNX) -> find crown (top of hair) and chin ->
crop/scale so head height and top margin match the chosen country standard ->
replace background -> optional mild enhancement -> output JPEG (+ 4x6 print sheet).
"""
from __future__ import annotations

import hashlib
import io
import math
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

MODEL_DIR = Path(__file__).parent / "models"
DPI = 300
SEG_SIZE = int(os.getenv("SEG_SIZE", "256"))   # U2Net input (model edited to accept any size); 320 is native, smaller uses less RAM
MAX_SIDE = int(os.getenv("MAX_PHOTO_SIDE", "1600"))
MM = DPI / 25.4  # pixels per mm at 300 DPI


@dataclass(frozen=True)
class Spec:
    id: str
    label: str
    w_mm: float
    h_mm: float
    head_ratio: float      # chin-to-crown height / photo height (target)
    head_range: tuple      # allowed (min, max) ratio, for the compliance note
    top_ratio: float       # gap above crown / photo height
    bg: tuple              # RGB background

    @property
    def size_px(self):
        return round(self.w_mm * MM), round(self.h_mm * MM)


WHITE, LIGHT_GREY = (255, 255, 255), (236, 236, 236)
SPECS = {s.id: s for s in [
    Spec("us",  "United States – passport / visa / green card (2×2 in)", 50.8, 50.8, 0.60, (0.50, 0.69), 0.10, WHITE),
    Spec("uk",  "United Kingdom – passport (35×45 mm)",                 35, 45, 0.70, (0.64, 0.76), 0.08, LIGHT_GREY),
    Spec("eu",  "Schengen / EU – passport & visa (35×45 mm)",           35, 45, 0.75, (0.71, 0.80), 0.07, LIGHT_GREY),
    Spec("in",  "India – passport (35×45 mm)",                          35, 45, 0.75, (0.70, 0.80), 0.07, WHITE),
    Spec("in2", "India – OCI / visa (2×2 in)",                          50.8, 50.8, 0.62, (0.50, 0.69), 0.10, WHITE),
    Spec("ca",  "Canada – passport (50×70 mm)",                         50, 70, 0.48, (0.44, 0.51), 0.17, WHITE),
    Spec("au",  "Australia – passport (35×45 mm)",                      35, 45, 0.75, (0.71, 0.80), 0.07, WHITE),
    Spec("cn",  "China – visa (33×48 mm)",                              33, 48, 0.64, (0.58, 0.69), 0.08, WHITE),
]}

BACKGROUNDS = {"white": WHITE, "light_grey": LIGHT_GREY, "light_blue": (205, 225, 245)}


class PhotoError(Exception):
    pass


# ---------- models (loaded once, lazily) ----------
_session = None
_face_cc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
_face_alt = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml")
_eye_cc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml")


def _seg_session():
    global _session
    if _session is None:
        # Memory matters more than speed on a small (512 MB) instance:
        # no arena / memory-pattern caching, single thread.
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        _session = ort.InferenceSession(str(MODEL_DIR / "u2netp.onnx"), opts,
                                        providers=["CPUExecutionProvider"])
    return _session


def _person_mask(rgb: np.ndarray) -> np.ndarray:
    """Soft foreground mask in [0,1], same size as image."""
    h, w = rgb.shape[:2]
    x = cv2.resize(rgb, (SEG_SIZE, SEG_SIZE), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    x = (x - (0.485, 0.456, 0.406)) / (0.229, 0.224, 0.225)
    x = x.transpose(2, 0, 1)[None].astype(np.float32)
    sess = _seg_session()
    out = sess.run([sess.get_outputs()[0].name], {sess.get_inputs()[0].name: x})[0][0, 0]
    out = (out - out.min()) / (out.max() - out.min() + 1e-8)
    m = cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)
    # sharpen the soft edge a little, then feather
    m = np.clip((m - 0.25) / 0.5, 0, 1)
    m = cv2.GaussianBlur(m, (0, 0), max(1.0, w / 800))
    return m


# ---------- geometry ----------
def _load(data: bytes) -> np.ndarray:
    try:
        im = Image.open(io.BytesIO(data))
        if im.format == "JPEG":
            im.draft("RGB", (MAX_SIDE, MAX_SIDE))  # decode big phone photos at reduced scale (saves RAM)
        im = ImageOps.exif_transpose(im).convert("RGB")
    except Exception:
        raise PhotoError("Couldn't read that image. Please upload a JPG or PNG photo.")
    if max(im.size) > MAX_SIDE:
        im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    if min(im.size) < 250:
        raise PhotoError("This photo is too small. Use a photo at least 600 pixels on each side.")
    return np.array(im)


def _detect_face(gray: np.ndarray):
    h, w = gray.shape
    min_side = max(40, int(min(h, w) * 0.08))
    kw = dict(scaleFactor=1.08, minNeighbors=5, minSize=(min_side, min_side))
    a = [tuple(map(int, f)) for f in _face_cc.detectMultiScale(gray, **kw)]
    b = [tuple(map(int, f)) for f in _face_alt.detectMultiScale(gray, **kw)]

    def iou(p, q):
        x0, y0 = max(p[0], q[0]), max(p[1], q[1])
        x1, y1 = min(p[0] + p[2], q[0] + q[2]), min(p[1] + p[3], q[1] + q[3])
        inter = max(0, x1 - x0) * max(0, y1 - y0)
        return inter / (p[2] * p[3] + q[2] * q[3] - inter)

    # A face counts when both detectors agree on it (cuts Haar false positives)
    confirmed = [f for f in a if any(iou(f, g) > 0.4 for g in b)]
    faces = sorted(confirmed or a or b, key=lambda f: f[2] * f[3], reverse=True)
    if not faces:
        raise PhotoError("No face found. Use a front-facing photo with your whole face clearly visible.")
    if len(confirmed) > 1 and confirmed and sorted(confirmed, key=lambda f: -f[2] * f[3])[1][2] > 0.6 * faces[0][2]:
        raise PhotoError("More than one face found. A passport photo must show only you.")
    return list(faces[0])


def _eye_angle(gray: np.ndarray, face) -> float:
    x, y, w, h = face
    roi = gray[y: y + int(h * 0.55), x: x + w]
    eyes = _eye_cc.detectMultiScale(roi, 1.1, 6, minSize=(w // 10, w // 10))
    if len(eyes) < 2:
        return 0.0
    eyes = sorted(eyes, key=lambda e: e[2] * e[3], reverse=True)[:2]
    (x1, y1), (x2, y2) = [(ex + ew / 2, ey + eh / 2) for ex, ey, ew, eh in sorted(eyes, key=lambda e: e[0])]
    if abs(x2 - x1) < w * 0.2:
        return 0.0
    ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
    return ang if abs(ang) <= 15 else 0.0


def _crown_y(mask: np.ndarray, face) -> int:
    """Top of the head: highest foreground row above the face, within the face's columns."""
    x, y, w, h = face
    cx0, cx1 = x + int(w * 0.25), x + int(w * 0.75)
    col = (mask[: y + h // 2, cx0:cx1] > 0.5).mean(axis=1)
    rows = np.where(col > 0.3)[0]
    est = int(y - 0.28 * h)  # fallback: typical hair height above a Haar face box
    if not len(rows):
        return max(0, est)
    top = int(rows[0])
    # guard against the mask grabbing background clutter far above the head
    return top if top >= y - 0.7 * h else max(0, est)


# ---------- enhancement ----------
def _enhance(rgb: np.ndarray, fg: np.ndarray) -> np.ndarray:
    img = rgb.astype(np.float32)
    # gentle grey-world white balance on the person only
    m = fg > 0.5
    if m.sum() > 1000:
        means = img[m].mean(axis=0)
        gain = np.clip(means.mean() / (means + 1e-6), 0.9, 1.1)
        img = img * (0.5 + 0.5 * gain)  # half-strength correction
    img = np.clip(img, 0, 255).astype(np.uint8)
    # light local contrast on luminance
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8)).apply(lab[..., 0])
    lab[..., 0] = cv2.addWeighted(lab[..., 0], 0.5, l, 0.5, 0)
    img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    # mild unsharp mask
    blur = cv2.GaussianBlur(img, (0, 0), 1.2)
    return cv2.addWeighted(img, 1.25, blur, -0.25, 0)


# ---------- main ----------
# The slow part (face + background analysis) depends only on the uploaded image, so keep the
# last few results: changing country, background or nudging the crop then takes a fraction of a second.
_CACHE: "OrderedDict[str, dict]" = OrderedDict()
_CACHE_SIZE = int(os.getenv("PHOTO_CACHE_SIZE", "3"))
_cache_lock = threading.Lock()


def _analyze(data: bytes) -> dict:
    key = hashlib.sha1(data).hexdigest()
    with _cache_lock:
        if key in _CACHE:
            _CACHE.move_to_end(key)
            return _CACHE[key]

    rgb = _load(data)
    gray = cv2.equalizeHist(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    face = _detect_face(gray)

    # Level the eyes, then re-detect on the straightened image
    angle = _eye_angle(gray, face)
    if abs(angle) > 1.0:
        x, y, w, h = face
        M = cv2.getRotationMatrix2D((x + w / 2, y + h / 2), angle, 1.0)
        rgb = cv2.warpAffine(rgb, M, (rgb.shape[1], rgb.shape[0]), flags=cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_REPLICATE)
        gray = cv2.equalizeHist(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        try:
            face = _detect_face(gray)
        except PhotoError:
            pass
    del gray

    mask = _person_mask(rgb)
    if (mask > 0.5).mean() < 0.03:
        raise PhotoError("Couldn't separate you from the background. Try a photo with a plainer background.")

    x, y, w, h = face
    # The face itself must never be treated as background: force an ellipse over it
    face_cover = float((mask[y:y + h, x:x + w] > 0.5).mean())
    ell = np.zeros(mask.shape, np.float32)
    cv2.ellipse(ell, (x + w // 2, y + int(h * 0.55)), (int(w * 0.45), int(h * 0.6)), 0, 0, 360, 1.0, -1)
    ell = cv2.GaussianBlur(ell, (0, 0), max(2.0, w / 25))
    mask = np.maximum(mask, ell)
    del ell
    crown = _crown_y(mask, face)

    a = {
        "rgb": rgb,
        "mask": (mask * 255).astype(np.uint8),  # 4x smaller than float32 while cached
        "face": face, "angle": angle, "face_cover": face_cover, "crown": crown,
    }
    with _cache_lock:
        _CACHE[key] = a
        while len(_CACHE) > _CACHE_SIZE:
            _CACHE.popitem(last=False)
    return a


def make_passport_photo(
    data: bytes, spec_id: str = "us", background: str | None = None, enhance: bool = True,
    zoom: float = 1.0, shift_x: float = 0.0, shift_y: float = 0.0,
) -> dict:
    spec = SPECS.get(spec_id)
    if spec is None:
        raise PhotoError("Unknown photo type.")
    bg = BACKGROUNDS.get(background) if background else spec.bg
    bg = bg or spec.bg

    an = _analyze(data)
    rgb, face, angle, face_cover, crown = an["rgb"], an["face"], an["angle"], an["face_cover"], an["crown"]
    x, y, w, h = face
    chin = int(y + h * 1.04)  # Haar boxes end just about at the chin
    head_h = max(chin - crown, 1)
    cx = x + w / 2

    out_w, out_h = spec.size_px
    scale = (spec.head_ratio * out_h) / head_h * zoom
    head_px = head_h * scale
    top_px = spec.top_ratio * out_h + (spec.head_ratio * out_h - head_px) / 2
    # translation so that crown sits at top_px and face is centred
    tx = out_w / 2 - cx * scale + shift_x * out_w
    ty = top_px - crown * scale + shift_y * out_h
    A = np.float32([[scale, 0, tx], [0, scale, ty]])

    person = cv2.warpAffine(rgb, A, (out_w, out_h), flags=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC,
                            borderMode=cv2.BORDER_REPLICATE)
    alpha = cv2.warpAffine(an["mask"], A, (out_w, out_h), flags=cv2.INTER_LINEAR, borderValue=0).astype(np.float32) / 255.0
    if enhance:
        person = _enhance(person, alpha)

    a = alpha[..., None]
    photo = (person.astype(np.float32) * a + np.array(bg, np.float32) * (1 - a)).astype(np.uint8)

    warnings = []
    if face_cover < 0.75:
        warnings.append("The background is busy, so the cut-out may be rough. A plain, light wall behind you gives the best result.")
    if scale > 2.5:
        warnings.append("The face is small in the original photo, so the result may look soft. Use a closer, higher-resolution photo.")
    if crown <= 2:
        warnings.append("The top of the head is cut off in the original photo. Leave space above your head.")
    if chin + 0.15 * head_h > rgb.shape[0]:
        warnings.append("Your shoulders are cut off in the original photo. Include your shoulders.")

    photo_img = Image.fromarray(photo)
    return {
        "spec": spec,
        "photo": _jpeg(photo_img),
        "sheet": _jpeg(_print_sheet(photo_img)),
        "head_ratio": round(head_px / out_h, 3),
        "crown_frac": round((crown * scale + ty) / out_h, 3),
        "rotation": round(angle, 1),
        "warnings": warnings,
    }


def _jpeg(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=95, dpi=(DPI, DPI), subsampling=0)
    return buf.getvalue()


def _print_sheet(photo: Image.Image) -> Image.Image:
    """Tile photos on a 6x4 inch (4R) sheet at 300 DPI with grey cut lines."""
    W, H = 6 * DPI, 4 * DPI
    pw, ph = photo.size
    gap = int(0.08 * DPI)
    cols = max(1, (W - gap) // (pw + gap))
    rows = max(1, (H - gap) // (ph + gap))
    sheet = Image.new("RGB", (W, H), "white")
    ox = (W - (cols * pw + (cols - 1) * gap)) // 2
    oy = (H - (rows * ph + (rows - 1) * gap)) // 2
    arr = np.array(sheet)
    for r in range(rows):
        for c in range(cols):
            px, py = ox + c * (pw + gap), oy + r * (ph + gap)
            sheet.paste(photo, (px, py))
    arr = np.array(sheet)
    # thin grey cut guides around each photo
    for r in range(rows):
        for c in range(cols):
            px, py = ox + c * (pw + gap), oy + r * (ph + gap)
            cv2.rectangle(arr, (px - 1, py - 1), (px + pw, py + ph), (190, 190, 190), 1)
    return Image.fromarray(arr)
