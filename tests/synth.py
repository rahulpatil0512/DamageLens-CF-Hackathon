"""Synthetic test images (no downloads). All functions return H x W x 3 uint8 RGB arrays."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def texture(h: int, w: int, base: float = 190.0, amp: float = 14.0, seed: int = 0) -> np.ndarray:
    """Plaster-like multi-scale texture (grey)."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w), np.float32)
    for cells, a in ((4, 1.0), (16, 0.6), (64, 0.35), (256, 0.25)):
        small = rng.normal(0, 1, (max(2, h * cells // max(h, w)), cells)).astype(np.float32)
        acc += a * cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    acc += 0.35 * rng.normal(0, 1, (h, w)).astype(np.float32)
    g = np.clip(base + amp * acc / 1.5, 0, 255)
    return np.repeat(g[..., None], 3, axis=2).astype(np.uint8)


def white_wall_with_crack(h: int = 1200, w: int = 1600, seed: int = 1) -> np.ndarray:
    """Light wall (L ~ 0.78) with a wall/ceiling edge and a thin dark crack."""
    img = texture(h, w, base=200, amp=6, seed=seed)
    img[: h // 8] = np.clip(img[: h // 8].astype(int) + 25, 0, 255).astype(np.uint8)   # ceiling, brighter
    rng = np.random.default_rng(seed)
    pts = [(int(w * 0.35), int(h * 0.25))]
    for _ in range(14):
        x, y = pts[-1]
        pts.append((x + int(rng.integers(5, 25)), y + int(rng.integers(20, 45))))
    cv2.polylines(img, [np.array(pts, np.int32)], False, (70, 65, 60), 3, cv2.LINE_AA)
    return img


def scene(h: int = 1200, w: int = 1600, seed: int = 2) -> np.ndarray:
    """Generic indoor-ish scene: texture + some objects/edges (sharp)."""
    img = texture(h, w, base=150, amp=25, seed=seed)
    cv2.rectangle(img, (w // 10, h // 6), (w // 3, h // 2), (90, 70, 50), -1)
    cv2.rectangle(img, (w // 2, h // 3), (int(w * 0.85), int(h * 0.8)), (220, 220, 210), 6)
    cv2.circle(img, (int(w * 0.7), int(h * 0.25)), h // 10, (40, 60, 120), -1)
    for i in range(0, w, w // 20):
        cv2.line(img, (i, int(h * 0.85)), (i, h), (60, 60, 60), 2)
    return img


def blurry(img: np.ndarray, sigma: float = 12.0) -> np.ndarray:
    return cv2.GaussianBlur(img, (0, 0), sigma)


def dark(img: np.ndarray, factor: float = 0.06) -> np.ndarray:
    return (img.astype(np.float32) * factor).astype(np.uint8)


def odd_square(h: int = 448, w: int = 448, seed: int = 3) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Uniform-ish wall with one odd dark-red square; returns (image, square box_norm)."""
    img = texture(h, w, base=185, amp=4, seed=seed)
    x1, y1, s = int(w * 0.62), int(h * 0.22), int(w * 0.14)
    img[y1:y1 + s, x1:x1 + s] = (120, 30, 25)
    return img, (x1 / w, y1 / h, (x1 + s) / w, (y1 + s) / h)


def dark_line(h: int = 768, w: int = 1024, width: int = 3) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Light background with one straight dark diagonal-ish line; returns (image, box around the line)."""
    img = texture(h, w, base=215, amp=3, seed=4)
    p1, p2 = (int(w * 0.30), int(h * 0.30)), (int(w * 0.62), int(h * 0.72))
    cv2.line(img, p1, p2, (40, 40, 40), width, cv2.LINE_AA)
    box = (0.27, 0.26, 0.65, 0.76)
    return img, box


def draw_circle_mark(img: np.ndarray, center=(0.5, 0.5), radius=0.18, thickness=8, open_deg=0) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    c = (int(center[0] * w), int(center[1] * h))
    r = int(radius * min(h, w))
    cv2.ellipse(out, c, (int(r * 1.2), r), 10, open_deg // 2, 360 - open_deg // 2, (235, 20, 20), thickness, cv2.LINE_AA)
    return out


def draw_arrow_mark(img: np.ndarray, start=(0.15, 0.8), end=(0.5, 0.45), thickness=8) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    p1 = (int(start[0] * w), int(start[1] * h))
    p2 = (int(end[0] * w), int(end[1] * h))
    cv2.arrowedLine(out, p1, p2, (240, 30, 15), thickness, cv2.LINE_AA, tipLength=0.25)
    return out


def red_towel(img: np.ndarray) -> np.ndarray:
    """Filled, shaded red object (must NOT be a mark)."""
    out = img.copy()
    h, w = out.shape[:2]
    x1, y1, x2, y2 = int(w * 0.3), int(h * 0.3), int(w * 0.6), int(h * 0.75)
    shade = np.linspace(0.75, 1.0, x2 - x1)[None, :, None]
    out[y1:y2, x1:x2] = (np.array([220, 25, 30])[None, None] * shade).astype(np.uint8)
    return out


def brick_wall(h: int = 900, w: int = 1200) -> np.ndarray:
    out = np.full((h, w, 3), (190, 190, 185), np.uint8)
    bh, bw = 40, 110
    for r, y in enumerate(range(0, h, bh)):
        off = (bw // 2) if r % 2 else 0
        for x in range(-off, w, bw):
            cv2.rectangle(out, (x + 4, y + 4), (x + bw - 4, y + bh - 4), (205, 40, 35), -1)
    return out


def red_pipe(img: np.ndarray) -> np.ndarray:
    """Long straight red pipe with cylindrical shading (must NOT be a mark)."""
    out = img.copy()
    h, w = out.shape[:2]
    y0, th = int(h * 0.45), max(10, int(h * 0.03))
    prof = 0.65 + 0.35 * np.sin(np.linspace(0, np.pi, th))
    for i in range(th):
        out[y0 + i, int(w * 0.05): int(w * 0.95)] = (np.array([225, 30, 25]) * prof[i]).astype(np.uint8)
    return out


def save_jpeg(rgb: np.ndarray, path, quality: int = 92, exif_time: str | None = None, orientation: int | None = None) -> str:
    """Save RGB as JPEG, optionally with EXIF DateTimeOriginal and Orientation."""
    im = Image.fromarray(rgb)
    exif = Image.Exif()
    if exif_time:
        exif.get_ifd(0x8769)[36867] = exif_time
        exif[306] = exif_time
    if orientation:
        exif[274] = orientation
    im.save(str(path), "JPEG", quality=quality, exif=exif.tobytes())
    return str(path)
