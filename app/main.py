import asyncio
import base64
import gc
import os
import re
import shutil
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse
from starlette.background import BackgroundTask

from .compressor import CompressionError, compress_to_target
from .passport import BACKGROUNDS, SPECS, PhotoError, make_passport_photo

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "100"))
MAX_PHOTO_MB = 15
MIN_TARGET_KB = 20
STATIC = Path(__file__).parent / "static"

app = FastAPI(title="PDF Shrinker", version="1.1")
# One photo at a time keeps peak memory within a small instance
_photo_lock = asyncio.Semaphore(1)


@app.get("/", response_class=HTMLResponse)
def index():
    return (STATIC / "index.html").read_text()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/api/passport/specs")
def passport_specs():
    return [
        {"id": s.id, "label": s.label, "width_mm": s.w_mm, "height_mm": s.h_mm,
         "head_range": s.head_range, "default_bg": next(k for k, v in BACKGROUNDS.items() if v == s.bg)}
        for s in SPECS.values()
    ]


@app.post("/api/passport")
async def passport(
    file: UploadFile = File(...),
    spec: str = Form("us"),
    background: str = Form(""),
    enhance: bool = Form(True),
    zoom: float = Form(1.0),
    shift_x: float = Form(0.0),
    shift_y: float = Form(0.0),
):
    data = await file.read(MAX_PHOTO_MB * 1024 * 1024 + 1)
    if len(data) > MAX_PHOTO_MB * 1024 * 1024:
        raise HTTPException(413, f"Photo is larger than {MAX_PHOTO_MB} MB.")
    zoom = min(max(zoom, 0.7), 1.4)
    shift_x, shift_y = (min(max(v, -0.3), 0.3) for v in (shift_x, shift_y))
    try:
        async with _photo_lock:
            r = await run_in_threadpool(
                make_passport_photo, data, spec, background or None, enhance, zoom, shift_x, shift_y
            )
    except PhotoError as e:
        raise HTTPException(422, str(e))
    finally:
        gc.collect()
    s = r["spec"]
    w, h = s.size_px
    return {
        "photo": "data:image/jpeg;base64," + base64.b64encode(r["photo"]).decode(),
        "sheet": "data:image/jpeg;base64," + base64.b64encode(r["sheet"]).decode(),
        "label": s.label, "width_px": w, "height_px": h,
        "width_mm": s.w_mm, "height_mm": s.h_mm,
        "head_ratio": r["head_ratio"], "crown_frac": r["crown_frac"], "head_range": s.head_range,
        "rotation": r["rotation"], "warnings": r["warnings"],
    }


@app.post("/api/compress")
async def compress(
    file: UploadFile = File(...),
    max_size_kb: int = Form(..., description="Maximum allowed output size in KB"),
    allow_rasterize: bool = Form(True),
):
    if max_size_kb < MIN_TARGET_KB:
        raise HTTPException(400, f"Max size must be at least {MIN_TARGET_KB} KB.")

    workdir = Path(tempfile.mkdtemp(prefix="pdfshrink_"))
    cleanup = BackgroundTask(shutil.rmtree, workdir, ignore_errors=True)
    src = workdir / "input.pdf"

    # Stream upload to disk with a size cap
    limit, written = MAX_UPLOAD_MB * 1024 * 1024, 0
    with src.open("wb") as f:
        while chunk := await file.read(1024 * 1024):
            written += len(chunk)
            if written > limit:
                shutil.rmtree(workdir, ignore_errors=True)
                raise HTTPException(413, f"File is larger than {MAX_UPLOAD_MB} MB.")
            f.write(chunk)
    with src.open("rb") as f:
        if f.read(5) != b"%PDF-":
            shutil.rmtree(workdir, ignore_errors=True)
            raise HTTPException(400, "Please upload a PDF file.")

    try:
        result = await run_in_threadpool(
            compress_to_target, src, workdir, max_size_kb * 1024, allow_rasterize
        )
    except CompressionError as e:
        shutil.rmtree(workdir, ignore_errors=True)
        raise HTTPException(422, str(e))

    stem = re.sub(r"[^\w\-. ]", "_", Path(file.filename or "document").stem)[:80]
    headers = {
        "X-Original-Size": str(result.original_size),
        "X-Compressed-Size": str(result.size),
        "X-Target-Size": str(result.target),
        "X-Target-Met": "true" if result.target_met else "false",
        "X-Strategy": result.strategy,
        "Access-Control-Expose-Headers": "X-Original-Size, X-Compressed-Size, X-Target-Size, X-Target-Met, X-Strategy",
    }
    return FileResponse(
        result.path,
        media_type="application/pdf",
        filename=f"{stem}-compressed.pdf",
        headers=headers,
        background=cleanup,
    )
