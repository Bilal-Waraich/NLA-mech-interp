"""Reading chest X-ray files: headers without pixels, decoding, and the model input of each preprocessing.

Two preprocessings (build spec WP2a items 4-6):

``thesis``  reproduces the thesis harvest exactly, so that the tap check can compare with the archived
            activations: DICOM ``pixel_array`` min-max scaled and truncated to 8 bit (no VOI LUT, no
            MONOCHROME1 inversion); PNG / JPEG converted to 8-bit grey without scaling; squashed to 224 px with
            LANCZOS; grey replicated to three channels; divided by 255. The SIIM loader of the thesis added
            1e-8 to the min-max denominator and the RSNA loader did not; ``thesis_epsilon`` keeps that
            difference (in float32 it only matters for nearly constant images).
``clean``   DICOM ``pixel_array``, then the VOI LUT (else the window tags, else unchanged), MONOCHROME1
            inverted; every image min-max scaled to [0, 1] in float; then the common view (centred square crop
            or squash, ``boxes.py``) resized to ``size`` with bicubic antialiasing and clamped to [0, 1]; grey
            replicated to three channels. No mean / std normalisation (UMedPT expects [0, 1]). PNG / JPEG are read
            as 8-bit grey, 16-bit grey PNGs at full depth.

A file that cannot be read raises ``ImageReadError`` with its id: the harvest never skips an image silently.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .boxes import SquareCrop

THESIS_SIZE = 224
CLEAN_SIZE = 512
VIEWS = ("crop", "squash")
DICOM_SUFFIXES = (".dcm", ".dicom")


class ImageReadError(RuntimeError):
    """An image file could not be read or decoded; the message names the image."""


def is_dicom(path: Path) -> bool:
    return path.suffix.lower() in DICOM_SUFFIXES


def _dcmread(path: Path, header_only: bool):
    import pydicom  # optional dependency (pyproject group "harvest")

    return pydicom.dcmread(str(path), stop_before_pixels=header_only)


@dataclass
class Header:
    """What the header pass records per image (build spec section 3.1 and WP2a item 3)."""

    width: int
    height: int
    photometric: str | None = None
    bits_stored: int | None = None
    has_voi_lut: bool | None = None
    has_window: bool | None = None
    patient_id: str | None = None
    view: str | None = None
    sex: str | None = None
    age: str | None = None


class UnreadableAtSourceError(ImageReadError):
    """The stored file itself is damaged: separate downloads gave the same undecodable bytes."""


def read_header(path: Path, image_id: str = "") -> Header:
    """Image size and DICOM fields, without decoding pixels.

    For DICOM the size is ``Columns`` x ``Rows``; for PNG / JPEG PIL reads it from the file header (``open`` is
    lazy). Raises ``ImageReadError`` if the file is missing or unreadable.
    """
    try:
        if is_dicom(path):
            ds = _dcmread(path, header_only=True)

            def text(tag: str) -> str | None:
                value = getattr(ds, tag, None)
                return None if value is None or str(value).strip() == "" else str(value).strip()

            return Header(
                width=int(ds.Columns), height=int(ds.Rows), photometric=text("PhotometricInterpretation"),
                bits_stored=int(ds.BitsStored) if "BitsStored" in ds else None,
                has_voi_lut="VOILUTSequence" in ds,
                has_window="WindowCenter" in ds and "WindowWidth" in ds,
                patient_id=text("PatientID"), view=text("ViewPosition"), sex=text("PatientSex"),
                age=text("PatientAge"),
            )
        with Image.open(path) as img:
            width, height = img.size
        return Header(width=width, height=height)
    except Exception as exc:  # noqa: BLE001 - any failure stops the run with the image named
        raise ImageReadError(f"cannot read header of {image_id or path}: {exc}") from exc


def _min_max(arr: np.ndarray, epsilon: float = 0.0) -> np.ndarray:
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo + epsilon <= 0:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - lo) / (hi - lo + epsilon)).astype(np.float32)


def decode_clean(path: Path, image_id: str = "") -> np.ndarray:
    """Grey image as float32 ``[H, W]`` in [0, 1] under the clean rules (module docstring)."""
    try:
        if is_dicom(path):
            from pydicom.pixels import apply_voi_lut

            ds = _dcmread(path, header_only=False)
            arr = ds.pixel_array.astype(np.float64)
            # apply_voi_lut uses the VOI LUT sequence if present, else WindowCenter / WindowWidth, else
            # returns the input: the standard display mapping of these 12-16-bit files.
            arr = np.asarray(apply_voi_lut(arr, ds), dtype=np.float64)
            if str(getattr(ds, "PhotometricInterpretation", "")).strip() == "MONOCHROME1":
                # MONOCHROME1 stores bright as low values; invert so that bone is bright in every dataset.
                arr = arr.max() - arr
        else:
            with Image.open(path) as img:
                # 16-bit grey PNGs are read at full depth: convert("L") would clip them at 255 instead of scaling.
                if img.mode.startswith("I"):
                    arr = np.asarray(img, dtype=np.float64)
                else:
                    arr = np.asarray(img.convert("L"), dtype=np.float64)
    except Exception as exc:  # noqa: BLE001
        raise ImageReadError(f"cannot decode {image_id or path}: {exc}") from exc
    if arr.ndim != 2:
        raise ImageReadError(f"{image_id or path}: expected one grey channel, got shape {arr.shape}")
    return _min_max(arr)


def thesis_image(path: Path, thesis_epsilon: float = 0.0, image_id: str = "") -> Image.Image:
    """8-bit grey PIL image exactly as the thesis loaders built it, before resizing."""
    try:
        if is_dicom(path):
            arr = _dcmread(path, header_only=False).pixel_array.astype(np.float32)
            scaled = _min_max(arr, thesis_epsilon)
            # astype(uint8) truncates; the thesis did the same, which the tap check relies on.
            return Image.fromarray((scaled * 255).astype(np.uint8), mode="L")
        with Image.open(path) as img:
            return img.convert("L")
    except Exception as exc:  # noqa: BLE001
        raise ImageReadError(f"cannot decode {image_id or path}: {exc}") from exc


def thesis_input(path: Path, thesis_epsilon: float = 0.0, image_id: str = "") -> torch.Tensor:
    """``[3, 224, 224]`` float32 model input of the thesis harvest."""
    img = thesis_image(path, thesis_epsilon, image_id)
    if img.size != (THESIS_SIZE, THESIS_SIZE):
        img = img.resize((THESIS_SIZE, THESIS_SIZE), Image.LANCZOS)
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def common_view(grey: np.ndarray, view: str, size: int = CLEAN_SIZE) -> torch.Tensor:
    """``[3, size, size]`` float32 model input from a [0, 1] grey image under the common view.

    ``crop`` takes the largest centred square (``SquareCrop``, the same window ``boxes.crop_boxes`` uses);
    ``squash`` resizes the whole image to a square. Resizing is bicubic with antialiasing, then clamped to
    [0, 1] because bicubic overshoots at edges.
    """
    if view not in VIEWS:
        raise ValueError(f"view must be one of {VIEWS}, got {view!r}")
    t = torch.from_numpy(np.ascontiguousarray(grey, dtype=np.float32))[None, None]
    if view == "crop":
        h, w = grey.shape
        crop = SquareCrop.centred(w, h)
        t = t[..., crop.y0:crop.y0 + crop.side, crop.x0:crop.x0 + crop.side]
    out = F.interpolate(t, size=(size, size), mode="bicubic", align_corners=False, antialias=True)
    return out.clamp_(0.0, 1.0)[0].expand(3, size, size).contiguous()


def clean_input(path: Path, view: str, size: int = CLEAN_SIZE, image_id: str = "") -> torch.Tensor:
    """``[3, size, size]`` model input under the clean rules."""
    return common_view(decode_clean(path, image_id), view, size)
