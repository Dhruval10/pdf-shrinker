"""
Target-size PDF compression.

Strategy (stops as soon as the file fits under the limit, keeping the best quality):
  1. Already small enough        -> return original untouched.
  2. Lossless optimisation        -> pikepdf: recompress streams, object streams, drop junk.
  3. Ghostscript image downsample -> binary search over a quality ladder (DPI + JPEG quality).
                                     Text and vectors stay sharp and selectable.
  4. Rasterize fallback (opt-in)  -> render every page to a JPEG (PyMuPDF), for scanned or
                                     vector-heavy PDFs that won't shrink otherwise.
If nothing fits, the smallest result produced is returned with target_met=False.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import pikepdf
import pymupdf

GS_BIN = shutil.which("gs") or shutil.which("gswin64c") or "gs"
GS_TIMEOUT = int(os.getenv("GS_TIMEOUT", "180"))

# (image DPI, JPEG quality) — ordered from best quality to smallest size.
GS_LADDER = [
    (300, 90), (220, 85), (170, 80), (150, 75), (130, 70), (110, 65),
    (96, 60), (85, 55), (72, 50), (62, 42), (50, 35), (40, 28),
]
# (render DPI, JPEG quality, grayscale)
RASTER_LADDER = [
    (150, 70, False), (120, 60, False), (100, 50, False), (85, 45, False),
    (72, 40, False), (60, 35, False), (72, 40, True), (50, 30, True), (40, 25, True),
]


@dataclass
class Result:
    path: Path
    original_size: int
    size: int
    target: int
    target_met: bool
    strategy: str
    attempts: list[dict] = field(default_factory=list)


class CompressionError(Exception):
    pass


def _size(p: Path) -> int:
    return p.stat().st_size


def _lossless(src: Path, dst: Path) -> None:
    with pikepdf.open(src) as pdf:
        try:
            del pdf.Root.Metadata  # XMP metadata blobs can be surprisingly large
        except (KeyError, AttributeError):
            pass
        pdf.remove_unreferenced_resources()
        pdf.save(
            dst,
            compress_streams=True,
            recompress_flate=True,
            object_stream_mode=pikepdf.ObjectStreamMode.generate,
            stream_decode_level=pikepdf.StreamDecodeLevel.generalized,
        )


def _ghostscript(src: Path, dst: Path, dpi: int, jpeg_q: int) -> None:
    args = [
        GS_BIN, "-q", "-dNOPAUSE", "-dBATCH", "-dSAFER",
        "-sDEVICE=pdfwrite", "-dCompatibilityLevel=1.5",
        "-dDetectDuplicateImages=true", "-dCompressFonts=true", "-dSubsetFonts=true",
        "-dAutoRotatePages=/None",
        "-dPassThroughJPEGImages=false",  # force re-encode of existing JPEGs
    ]
    for kind in ("Color", "Gray"):
        args += [
            f"-dDownsample{kind}Images=true",
            f"-d{kind}ImageDownsampleType=/Bicubic",
            f"-d{kind}ImageResolution={dpi}",
            f"-d{kind}ImageDownsampleThreshold=1.0",
            f"-dAutoFilter{kind}Images=false",
            f"-d{kind}ImageFilter=/DCTEncode",
        ]
    args += [
        "-dDownsampleMonoImages=true", f"-dMonoImageResolution={max(dpi * 2, 150)}",
        "-dMonoImageDownsampleThreshold=1.0",
        f"-dJPEGQ={jpeg_q}",
        f"-sOutputFile={dst}", str(src),
    ]
    proc = subprocess.run(args, capture_output=True, timeout=GS_TIMEOUT)
    if proc.returncode != 0 or not dst.exists():
        raise CompressionError(f"Ghostscript failed: {proc.stderr.decode(errors='ignore')[:300]}")


def _rasterize(src: Path, dst: Path, dpi: int, jpeg_q: int, gray: bool) -> None:
    out = pymupdf.open()
    with pymupdf.open(src) as doc:
        for page in doc:
            pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY if gray else pymupdf.csRGB)
            img = pix.tobytes("jpeg", jpg_quality=jpeg_q)
            new_page = out.new_page(width=page.rect.width, height=page.rect.height)
            new_page.insert_image(new_page.rect, stream=img)
    out.save(dst, garbage=4, deflate=True)
    out.close()


def compress_to_target(
    src: Path, workdir: Path, target_bytes: int, allow_rasterize: bool = True
) -> Result:
    original = _size(src)
    attempts: list[dict] = []
    best: tuple[int, Path, str] = (original, src, "original")

    def record(path: Path, label: str) -> bool:
        nonlocal best
        s = _size(path)
        attempts.append({"strategy": label, "size": s})
        if s < best[0]:
            best = (s, path, label)
        return s <= target_bytes

    def done(path: Path, label: str, met: bool) -> Result:
        return Result(path, original, _size(path), target_bytes, met, label, attempts)

    # 1. Already fits
    if original <= target_bytes:
        return done(src, "original (already under limit)", True)

    # Validate the PDF early so we fail with a clean message
    try:
        with pikepdf.open(src):
            pass
    except pikepdf.PasswordError:
        raise CompressionError("This PDF is password-protected. Remove the password and try again.")
    except Exception:
        raise CompressionError("This file doesn't look like a valid PDF.")

    # 2. Lossless
    lossless = workdir / "lossless.pdf"
    try:
        _lossless(src, lossless)
        if record(lossless, "lossless optimisation"):
            return done(lossless, "lossless optimisation", True)
    except Exception:
        lossless = src
    base = lossless if _size(lossless) < original else src

    # 3. Ghostscript ladder — binary search for the highest-quality step that fits
    lo, hi, fit_idx = 0, len(GS_LADDER) - 1, None
    tried: dict[int, Path] = {}
    while lo <= hi:
        mid = (lo + hi) // 2
        dpi, q = GS_LADDER[mid]
        out = workdir / f"gs_{dpi}_{q}.pdf"
        try:
            _ghostscript(base, out, dpi, q)
        except (CompressionError, subprocess.TimeoutExpired):
            break
        tried[mid] = out
        if record(out, f"image downsample {dpi} DPI, JPEG q{q}"):
            fit_idx, hi = mid, mid - 1
        else:
            lo = mid + 1
    if fit_idx is not None:
        dpi, q = GS_LADDER[fit_idx]
        win_path, win_label = tried[fit_idx], f"image downsample {dpi} DPI, JPEG q{q}"
        # Refine: the ladder is coarse, so try a setting halfway to the next-better step
        # to use more of the size budget (= better quality) when it still fits.
        if fit_idx > 0:
            (d1, q1), (d2, q2) = GS_LADDER[fit_idx - 1], GS_LADDER[fit_idx]
            rd, rq = (d1 + d2) // 2, (q1 + q2) // 2
            out = workdir / f"gs_{rd}_{rq}.pdf"
            try:
                _ghostscript(base, out, rd, rq)
                label = f"image downsample {rd} DPI, JPEG q{rq}"
                if record(out, label) and _size(out) > _size(win_path):
                    win_path, win_label = out, label
            except (CompressionError, subprocess.TimeoutExpired):
                pass
        return done(win_path, win_label, True)

    # 4. Rasterize fallback
    if allow_rasterize:
        for dpi, q, gray in RASTER_LADDER:
            out = workdir / f"raster_{dpi}_{q}_{int(gray)}.pdf"
            label = f"rasterized {dpi} DPI, JPEG q{q}{', grayscale' if gray else ''}"
            try:
                _rasterize(src, out, dpi, q, gray)
            except Exception:
                break
            if record(out, label):
                return done(out, label, True)

    size, path, label = best
    return done(path, label, False)
