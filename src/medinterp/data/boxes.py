"""Geometry of the common view (protocol section 2): centred square crop or squash, and what it does to boxes.

Boxes are ``(x0, y0, x1, y1)`` in original image pixels, as in ``manifests.py`` (``boxes_xyxy_px``).
The crop is the largest centred square of the image. A box is clipped to the crop; it is *dropped* when less
than half of its area lies inside (build spec WP2a item 5). A squash keeps every box and rescales the two axes
separately. Both views map surviving boxes to the coordinates of a square image of side ``out_size``.
"""
from __future__ import annotations

from dataclasses import dataclass

Box = tuple[float, float, float, float]

# Share of a box's area that must stay inside the crop for the box to be kept (build spec WP2a item 5).
MIN_INSIDE_SHARE = 0.5


@dataclass(frozen=True)
class SquareCrop:
    """The largest centred square of a ``width`` x ``height`` image: ``[x0, x0 + side) x [y0, y0 + side)``.

    Offsets are whole pixels (an odd difference puts the extra pixel on the right or bottom), and
    ``images.common_view`` cuts exactly this window, so boxes and pixels stay aligned.
    """

    x0: int
    y0: int
    side: int

    @classmethod
    def centred(cls, width: int, height: int) -> "SquareCrop":
        if width <= 0 or height <= 0:
            raise ValueError(f"image size must be positive, got {width} x {height}")
        side = min(width, height)
        return cls((width - side) // 2, (height - side) // 2, side)


def box_area(box: Box) -> float:
    x0, y0, x1, y1 = box
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def crop_boxes(boxes: list[Box], width: int, height: int, out_size: int | None = None
               ) -> tuple[list[Box], int]:
    """Clip ``boxes`` to the centred square crop and express them in crop coordinates.

    Parameters:
      boxes     boxes in original pixels
      width, height  original image size
      out_size  if given, coordinates are scaled from the crop's side to ``out_size``
    Returns ``(kept boxes, number dropped)``. A degenerate box (zero area) counts as dropped, because it cannot
    have half of its area inside anything.
    """
    crop = SquareCrop.centred(width, height)
    scale = 1.0 if out_size is None else out_size / crop.side
    kept: list[Box] = []
    dropped = 0
    for box in boxes:
        area = box_area(box)
        x0, y0 = max(box[0], crop.x0), max(box[1], crop.y0)
        x1, y1 = min(box[2], crop.x0 + crop.side), min(box[3], crop.y0 + crop.side)
        inside = box_area((x0, y0, x1, y1))
        if area <= 0 or inside < MIN_INSIDE_SHARE * area:
            dropped += 1
            continue
        kept.append(((x0 - crop.x0) * scale, (y0 - crop.y0) * scale,
                     (x1 - crop.x0) * scale, (y1 - crop.y0) * scale))
    return kept, dropped


def squash_boxes(boxes: list[Box], width: int, height: int, out_size: int) -> list[Box]:
    """Rescale ``boxes`` for an image squashed from ``width`` x ``height`` to ``out_size`` x ``out_size``."""
    sx, sy = out_size / width, out_size / height
    return [(b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy) for b in boxes]
