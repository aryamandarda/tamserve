"""A frame with what is tracked on it drawn in: each object tinted and outlined in a
colour of its own, with its name and number beside it. For looking at, in a browser or
a video file; the masks themselves are in the updates."""
from __future__ import annotations

import functools
import io

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Colours that stay apart for people who see colour differently (Okabe and Ito's), without the black.
_COLOURS = np.array([(230, 159, 0), (86, 180, 233), (0, 158, 115), (240, 228, 66),
                     (0, 114, 178), (213, 94, 0), (204, 121, 167)], np.float32)
_TINT = 0.45  # how much of an object's colour covers it


def colour(obj) -> tuple:
    """An object's colour: the same for the same object on every frame."""
    return tuple(int(v) for v in _COLOURS[(obj if isinstance(obj, int) else sum(str(obj).encode())) % len(_COLOURS)])


@functools.lru_cache
def _font(size):
    return ImageFont.load_default(size=size)


def draw(frame: np.ndarray, masks: dict, names: dict | None = None) -> Image.Image:
    """frame: H x W x 3 uint8 RGB. masks: object -> H x W bool array, at the frame's size.
    names: object -> what to call it, for those that have a name. Returns the picture."""
    out, labels = np.array(frame), []
    for obj, mask in masks.items():
        ys, xs = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
        if not len(ys):
            continue
        # Only the object's own rectangle is touched: a frame is large and most objects are small.
        mask, part = (a[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1] for a in (mask, out))
        tone = np.array(colour(obj), np.float32)
        part[mask] = part[mask] + _TINT * (tone - part[mask])
        inside = np.pad(mask, 1)  # a pixel is on the edge if it is on the object and a neighbour is not
        inside = inside[:-2, 1:-1] & inside[2:, 1:-1] & inside[1:-1, :-2] & inside[1:-1, 2:]
        part[mask & ~inside] = tone
        labels.append((obj, int(xs[0]), int(ys[0])))
    picture = Image.fromarray(out)
    pen, font = ImageDraw.Draw(picture), _font(round(frame.shape[0] ** 0.5))  # 19 points on a 360-line picture, 27 on 720
    for obj, x, y in labels:
        label = f"{names[obj]} {obj}" if names and obj in names else str(obj)
        _, _, right, bottom = pen.textbbox((0, 0), label, font=font)
        x = min(x, frame.shape[1] - right - 6)
        y = y - bottom - 6 if y > bottom + 6 else y  # above the object, or inside it at the picture's top edge
        pen.rectangle((x, y, x + right + 6, y + bottom + 6), fill=colour(obj))
        pen.text((x + 3, y + 3), label, fill=(0, 0, 0), font=font)
    return picture


def jpeg(picture: Image.Image, quality: int = 80) -> bytes:
    data = io.BytesIO()
    picture.save(data, "JPEG", quality=quality)
    return data.getvalue()
