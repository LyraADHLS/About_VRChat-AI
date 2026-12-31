"""Crop an existing frame and match saved scenes without opening a game window."""

from __future__ import annotations

import io
from heapq import nsmallest

from . import VisionError

try:
    from PIL import Image, ImageFilter
except ImportError:
    Image = ImageFilter = None


# The centre 24 x 16 cells leave out most HUD and mirror overlays. Each cell
# uses four bits for the direction of horizontal and vertical changes in light.
_EDGE_BYTES = 24 * 16 // 2
_X_MASK = int.from_bytes(b"\x33" * _EDGE_BYTES)
_Y_MASK = int.from_bytes(b"\xcc" * _EDGE_BYTES)
# Unary levels make XOR count the *difference* between two colour levels.
_LEVELS = bytes((1 << (value // 32)) - 1 for value in range(256))
_COLOURS = 6 * 4 * 3


def portrait_region(jpeg: bytes, region: str) -> bytes:
    """Keep only the operator-selected rectangle. Never fall back to a full frame."""
    if Image is None:
        raise VisionError("保存外观需要 Pillow")
    try:
        left, top, right, bottom = map(int, region.split(","))
    except ValueError as exc:
        raise ValueError("请指定截图中的左,上,右,下四个像素坐标") from exc
    with Image.open(io.BytesIO(jpeg)) as source:
        if not (0 <= left < right <= source.width and 0 <= top < bottom <= source.height):
            raise ValueError(f"选区超出截图范围 {source.width}×{source.height}")
        portrait = source.crop((left, top, right, bottom)).convert("RGB")
        portrait.thumbnail((768, 768))
        output = io.BytesIO()
        portrait.save(output, format="JPEG", quality=94)
        return output.getvalue()


def _has_detail(shape: int) -> bool:
    # A blank screen or a lone horizon isn't a landmark.
    return (shape & _X_MASK).bit_count() >= 32 and (shape & _Y_MASK).bit_count() >= 32


def _views(jpeg: bytes, *, pan: bool) -> list[bytes]:
    if Image is None:
        return []
    try:
        with Image.open(io.BytesIO(jpeg), formats=["JPEG"]) as image:
            image.draft("RGB", (32, 24))
            grid = image.convert("RGB").resize((32, 24), Image.Resampling.BILINEAR)
    except (OSError, ValueError, Image.DecompressionBombError):
        return []
    grey = grid.convert("L").filter(ImageFilter.BoxBlur(0.5)).tobytes()
    edges = bytearray(len(grey))
    for i in range(33, len(grey) - 33):
        dx = grey[i + 1] - grey[i - 1]
        dy = grey[i + 32] - grey[i - 32]
        edges[i] = (dx > 10) | (dx < -10) << 1 | (dy > 10) << 2 | (dy < -10) << 3
    xs = (4, 3, 5, 2, 6, 1, 7) if pan else (4,)
    ys = (4, 3, 5, 2, 6) if pan else (4,)
    views = []
    for y in ys:
        for x in xs:
            start = y * 32 + x
            cells = b"".join(edges[i:i + 24] for i in range(start, start + 16 * 32, 32))
            shape = int.from_bytes(cells[::2]) | (int.from_bytes(cells[1::2]) << 4)
            if not _has_detail(shape):
                if x == y == 4:
                    return []
                continue
            colours = grid.resize((6, 4), Image.Resampling.BOX, (x, y, x + 24, y + 16))
            views.append(shape.to_bytes(_EDGE_BYTES) + colours.tobytes().translate(_LEVELS))
    return views


def scene_key(jpeg: bytes) -> bytes | None:
    if Image is None:
        return None  # Still eligible for indexing if vision is installed later.
    views = _views(jpeg, pan=False)
    return views[0] if views else b""


def _parts(key: bytes) -> tuple[int, int, int]:
    edges = int.from_bytes(key[:_EDGE_BYTES])
    return edges, edges.bit_count(), int.from_bytes(key[_EDGE_BYTES:])


def _band_masks(band_bytes: int, height: int) -> list[int]:
    """Select one vertical third at a time, in the packed edge or colour grid."""
    return [int.from_bytes((bytes(x) + b"\xff" * band_bytes + bytes(2 * band_bytes - x)) * height)
            for x in (0, band_bytes, 2 * band_bytes)]


_BANDS = tuple(zip(_band_masks(4, 16), _band_masks(6, 4)))


def _distance(key: bytes, probes: list[tuple[int, int, int]]) -> float:
    edges, count, colours = _parts(key)
    # Align the whole scene by Dice distance on edges plus mean colour error.
    _, aligned, rgb = min(
        ((edges ^ e).bit_count() / (count + n) + (colours ^ c).bit_count() / (8 * _COLOURS), e, c)
        for e, n, c in probes
    )
    # Give each third an equal vote. Blank areas can't establish a match,
    # and we can tolerate one obstruction if the other two agree strongly.
    scores = []
    for edge_mask, colour_mask in _BANDS:
        a, b = edges & edge_mask, aligned & edge_mask
        if min(a.bit_count(), b.bit_count()) < 24:
            scores.append(1.0)
            continue
        shape = (a ^ b).bit_count() / (a.bit_count() + b.bit_count())
        colour = ((colours ^ rgb) & colour_mask).bit_count() / (8 * _COLOURS / 3)
        scores.append(shape + colour)
    low, mid, high = sorted(scores)
    return min((low + mid + high) / 3, (low + mid) / 2 + 0.08)


def match_scene(jpeg: bytes, candidates: list[tuple[int, bytes]]) -> int | None:
    """Return at most one result, tolerating a small camera pan in either axis."""
    probes = [_parts(key) for key in _views(jpeg, pan=True)]
    if not probes:
        return None
    if len(candidates) > 128:
        # Keep the expensive alignment pass bounded even with a large album.
        centre = probes[0][2]
        candidates = nsmallest(128, candidates, key=lambda item: (
            int.from_bytes(item[1][-_COLOURS:]) ^ centre
        ).bit_count())
    best = runner_up = 1.0
    winner = None
    for number, key in candidates:
        if len(key) != _EDGE_BYTES + _COLOURS:
            continue
        distance = _distance(key, probes)
        if distance < best:
            best, runner_up, winner = distance, best, number
        elif distance < runner_up:
            runner_up = distance
    return winner if best <= 0.24 and runner_up - best >= 0.06 else None
