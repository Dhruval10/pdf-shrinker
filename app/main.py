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

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "100"))
MIN_TARGET_KB = 20
STATIC = Path(__file__).parent / "static"

app = FastAPI(title="PDF Shrinker", version="1.0")


@app.get("/", response_class=HTMLResponse)
def index():
    return (STATIC / "index.html").read_text()


@app.get("/health")
def health():
    return {"status": "ok"}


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
