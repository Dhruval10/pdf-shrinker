# PDF Shrinker + Passport Photo Maker

Two tools in one small web app: shrink a PDF under a size limit, and turn any photo into a passport or ID photo.

## Passport photos

`POST /api/passport` (multipart): `file`, `spec` (us, uk, eu, in, in2, ca, au, cn), optional `background` (white, light_grey, light_blue), `enhance`, `zoom` (0.7–1.4), `shift_x`, `shift_y` (−0.3–0.3). It returns JSON with the photo and a 4×6 print sheet as JPEG data URLs, plus the head-size ratio and any warnings. `GET /api/passport/specs` lists the supported sizes.

The pipeline works like this:

1. **Find the face** with OpenCV Haar cascades. Two detectors must agree, which cuts false positives.
2. **Level the eyes.**
3. **Remove the background** with U²-Net-p, a 4.5 MB ONNX model in `app/models/`.
4. **Find the head:** the top of the hair comes from the background mask, and the chin from the face box.
5. **Crop** so the head height and top margin match the country's rule.
6. **Fill the background** with the required colour.
7. **Enhance** with gentle white balance, CLAHE and sharpening.
8. **Output** the photo at 300 DPI.

## PDF shrinking

Web service that compresses a PDF to fit under a size limit the user picks (e.g. a 2 MB file → under 1 MB), keeping as much quality as it can.

## Run

**Docker (easiest):**
```bash
docker build -t pdf-shrinker .
docker run -p 8000:8000 pdf-shrinker
```

**Locally (Mac):**
```bash
brew install ghostscript
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```
Open http://localhost:8000

## API

`POST /api/compress` (multipart form)

| field | type | notes |
|---|---|---|
| `file` | PDF | required, up to `MAX_UPLOAD_MB` (default 100) |
| `max_size_kb` | int | required, ≥ 20 |
| `allow_rasterize` | bool | default `true`, lets it flatten pages to images as a last resort |

The response body is the compressed PDF. The headers report what happened:
`X-Original-Size`, `X-Compressed-Size`, `X-Target-Size`, `X-Target-Met` (`true`/`false`), `X-Strategy`.

```bash
curl -F file=@report.pdf -F max_size_kb=1024 -D - -o small.pdf http://localhost:8000/api/compress
```

## How it hits the target

It stops at the first step that fits:

1. **Already under the limit**: the original is returned untouched.
2. **Lossless** (pikepdf): recompresses streams, packs objects, strips metadata. No quality loss.
3. **Image downsampling** (Ghostscript): a binary search over a 12-step ladder of image DPI and JPEG quality (300 DPI/q90 down to 40 DPI/q28) finds the best-quality step that fits. A refinement pass then tries a setting halfway to the next-better step. Text and vector graphics stay sharp and selectable.
4. **Rasterize** (optional): renders each page as a JPEG, finishing with grayscale. This is for scanned or vector-heavy PDFs that won't shrink any other way.

If no step fits, it returns the smallest version it produced, with `X-Target-Met: false`.

## Config (env vars)
- `MAX_UPLOAD_MB` (default 100)
- `GS_TIMEOUT` seconds per Ghostscript run (default 180)

Each request's temp files are deleted after the response is sent. Password-protected and invalid PDFs get a clear 4xx error.
