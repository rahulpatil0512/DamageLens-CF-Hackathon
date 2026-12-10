"""Eye 1: model-free "where is something unusual" witness (DINOv2-with-registers small, patch rarity).

Algorithm (ported from the go/no-go notebook):

1. resize so the long side is 448 and both sides are multiples of 14; ImageNet normalisation;
2. patch tokens = ``last_hidden_state[0, 1 + num_register_tokens:]``;
3. L2-normalise, cosine similarity matrix, ignore patches within Chebyshev distance <= 1 (and itself),
   ``k = max(5, 3% of patches)``, ``rarity = 1 - mean(top-k similarities)``, reshaped to the patch grid;
4. hotspots: threshold ``mean + 2*std``, 8-connected components on the grid, boxes of the 5 largest
   components (normalised), ordered strongest first (by summed excess rarity).

The model is loaded once (``get_rarity_model()``) and calls are serialised with a lock: one forward pass at a
time is the fastest option on CPU and avoids thread oversubscription when several cases run concurrently.
"""
from __future__ import annotations

import logging
import threading
import time
from functools import lru_cache

import cv2
import numpy as np

from damagelens.contracts import BoxNorm, RarityResult
from damagelens.settings import cfg
from damagelens.timing import log_time

log = logging.getLogger("damagelens.eyes.rarity")

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)
PATCH = 14


def pick_device(device: str | None = None) -> str:
    """``cuda`` if available, else ``mps`` (Apple), else ``cpu``; an explicit ``device`` wins."""
    import torch

    if device:
        return device
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def grid_size(h: int, w: int, long_side: int = 448, patch: int = PATCH) -> tuple[int, int]:
    """Patch grid ``(gh, gw)`` for an image of ``h x w`` resized to ``long_side`` (multiples of ``patch``)."""
    n_long = max(1, round(long_side / patch))
    s = n_long / max(h, w)
    gh, gw = max(1, round(h * s)), max(1, round(w * s))
    return (n_long if h >= w else gh), (n_long if w > h else gw)


@lru_cache(maxsize=16)
def _neighbour_mask(gh: int, gw: int, radius: int) -> np.ndarray:
    ys, xs = np.divmod(np.arange(gh * gw), gw)
    return (np.abs(ys[:, None] - ys[None, :]) <= radius) & (np.abs(xs[:, None] - xs[None, :]) <= radius)


def rarity_grid(feats, gh: int, gw: int, k_fraction: float = 0.03, exclude_radius: int = 1) -> np.ndarray:
    """Rarity per patch from patch features ``(gh*gw, D)`` (torch tensor or numpy array) -> ``(gh, gw)`` float32."""
    import torch

    f = torch.as_tensor(feats).float()
    f = torch.nn.functional.normalize(f, dim=1)
    sim = f @ f.T
    mask = torch.from_numpy(_neighbour_mask(gh, gw, exclude_radius)).to(sim.device)
    sim = sim.masked_fill(mask, float("-inf"))
    n = f.shape[0]
    k = min(max(5, int(round(k_fraction * n))), max(1, n - int(mask[0].sum())))
    top = sim.topk(k, dim=1).values
    top = torch.where(torch.isfinite(top), top, torch.zeros_like(top))
    return (1.0 - top.mean(dim=1)).reshape(gh, gw).cpu().numpy().astype(np.float32)


def hotspots_from_grid(grid: np.ndarray, max_boxes: int = 5) -> list[BoxNorm]:
    """Boxes (normalised) of the largest connected regions above ``mean + 2*std``, strongest first."""
    gh, gw = grid.shape
    mu, sd = float(grid.mean()), float(grid.std())
    if sd <= 1e-8:
        return []
    thr = mu + 2 * sd
    binary = (grid > thr).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    comps = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        mass = float((grid[labels == i] - thr).sum())
        comps.append((area, mass, (x / gw, y / gh, (x + w) / gw, (y + h) / gh)))
    comps.sort(key=lambda c: -c[0])
    top = sorted(comps[:max_boxes], key=lambda c: -c[1])
    return [tuple(round(v, 4) for v in c[2]) for c in top]  # type: ignore[misc]


class RarityModel:
    """DINOv2 patch-rarity map. Load once, call ``run(rgb)`` per image (fp16 on CUDA, fp32 otherwise)."""

    def __init__(self, model_name: str | None = None, device: str | None = None, *, model=None,
                 long_side: int | None = None, k_fraction: float | None = None, exclude_radius: int | None = None):
        """``model`` lets tests inject a randomly initialised network (no download)."""
        import torch

        self.model_name = model_name or cfg("rarity.model", "facebook/dinov2-with-registers-small")
        self.device = pick_device(device)
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.long_side = int(long_side or cfg("rarity.long_side", 448))
        self.k_fraction = float(k_fraction or cfg("rarity.k_fraction", 0.03))
        self.exclude_radius = int(exclude_radius if exclude_radius is not None else cfg("rarity.exclude_radius", 1))
        t0 = time.perf_counter()
        if model is None:
            from transformers import AutoModel

            model = AutoModel.from_pretrained(self.model_name)
        self.model = model.to(self.device, self.dtype).eval()
        self.n_reg = int(getattr(self.model.config, "num_register_tokens", 0) or 0)
        self.patch = int(getattr(self.model.config, "patch_size", PATCH) or PATCH)
        self._lock = threading.Lock()
        log.info("rarity model %s on %s loaded in %.1f s", self.model_name, self.device, time.perf_counter() - t0)

    def _preprocess(self, rgb: np.ndarray):
        import torch

        h, w = rgb.shape[:2]
        gh, gw = grid_size(h, w, self.long_side, self.patch)
        x = cv2.resize(rgb, (gw * self.patch, gh * self.patch),
                       interpolation=cv2.INTER_AREA if max(h, w) > self.long_side else cv2.INTER_LINEAR)
        x = (x.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        t = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None]
        return t.to(self.device, self.dtype), gh, gw

    @log_time
    def run(self, rgb: np.ndarray) -> RarityResult:
        """Rarity grid + up to 5 hotspot boxes for one RGB image (any size)."""
        import torch

        t0 = time.perf_counter()
        x, gh, gw = self._preprocess(rgb)
        with self._lock, torch.inference_mode():
            out = self.model(pixel_values=x)
            feats = out.last_hidden_state[0, 1 + self.n_reg:]
            grid = rarity_grid(feats, gh, gw, self.k_fraction, self.exclude_radius)
        return RarityResult(grid=grid, hotspots=hotspots_from_grid(grid), seconds=round(time.perf_counter() - t0, 4))

    def embed(self, crop_rgb: np.ndarray) -> np.ndarray:
        """L2-normalised CLS embedding of a crop (224 px), reusing the loaded network. Used only as the fallback
        for matching the same damage across photos when the grouping call fails (merge.py)."""
        import torch

        x = cv2.resize(crop_rgb, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        xt = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None].to(self.device, self.dtype)
        with self._lock, torch.inference_mode():
            cls = self.model(pixel_values=xt).last_hidden_state[0, 0].float().cpu().numpy()
        return cls / (np.linalg.norm(cls) + 1e-9)


_singleton: RarityModel | None = None
_singleton_error: Exception | None = None
_singleton_lock = threading.Lock()


def get_rarity_model(retry: bool = False) -> RarityModel:
    """Module-level lazy singleton, so the pipeline loads the model only once (thread-safe).

    A failed load (e.g. no internet for the first download) is remembered and re-raised immediately on later
    calls, so concurrent cases do not each wait for download retries; pass ``retry=True`` to try again.
    """
    global _singleton, _singleton_error
    if _singleton is None:
        with _singleton_lock:
            if _singleton is None:
                if _singleton_error is not None and not retry:
                    raise _singleton_error
                try:
                    _singleton = RarityModel()
                    _singleton_error = None
                except Exception as exc:
                    _singleton_error = exc
                    raise
    return _singleton
