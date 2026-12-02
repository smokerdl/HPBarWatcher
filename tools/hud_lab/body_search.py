"""Experimental HUD search using only HP/ES and Mana bar bodies."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray
from .detector import DetectorConfig, _fit_hp_es_body, _fit_hp_es_row, _fit_mana_body, _fit_mana_row

@dataclass(frozen=True)
class BodySearchCandidate:
    body_x: int
    body_y: int
    hud_x: int
    hud_y: int
    hp_pixels: int
    es_pixels: int
    mana_pixels: int
    mean_error: float
    max_error: int

@dataclass(frozen=True)
class BodySearchResult:
    detected: bool
    candidate_count: int = 0
    candidate_positions: tuple[tuple[int, int], ...] = ()
    candidate_scores: tuple[tuple[int, int, float, int], ...] = ()
    candidate: BodySearchCandidate | None = None
    score_margin: float | None = None
    message: str = "HUD по телам полос не найден"
    @property
    def hp_pixels(self):
        return None if self.candidate is None else self.candidate.hp_pixels
    @property
    def es_pixels(self):
        return None if self.candidate is None else self.candidate.es_pixels
    @property
    def mana_pixels(self):
        return None if self.candidate is None else self.candidate.mana_pixels

def _min_palette_cost_map(image: NDArray[np.int16], palette: NDArray[np.int16]) -> NDArray[np.int32]:
    delta = np.abs(image[:, :, None, :] - palette[None, None, :, :])
    return delta.sum(axis=3).min(axis=2).astype(np.int32, copy=False)

def _validate_body_pair(image: NDArray[np.int16], body_x: int, body_y: int,
                        config: DetectorConfig) -> BodySearchCandidate | None:
    r = config.renderer
    w, h = r.body_width, r.body_height
    hp = image[body_y:body_y+h, body_x:body_x+w, :]
    my = body_y + r.mana_y_offset
    mana = image[my:my+h, body_x:body_x+w, :]
    shape = (h, w, 3)
    if hp.shape != shape or mana.shape != shape:
        return None
    hp_px, es_px, hp_exp, _, hp_max = _fit_hp_es_body(hp, r)
    mana_px, mana_exp, _, mana_max = _fit_mana_body(mana, r)
    hp_rows = tuple(_fit_hp_es_row(hp[j], j, r) for j in range(h))
    mana_rows = tuple(_fit_mana_row(mana[j], j, r) for j in range(h))
    if len(set(hp_rows)) != 1 or len(set(mana_rows)) != 1:
        return None
    if hp_rows[0] != (hp_px, es_px) or mana_rows[0] != mana_px:
        return None
    hd = np.abs(hp - hp_exp)
    md = np.abs(mana - mana_exp)
    mean = float((hd.sum(dtype=np.int64) + md.sum(dtype=np.int64)) / (2*h*w*3))
    max_error = int(max(hp_max, mana_max))
    if max_error > config.max_channel_delta or mean > config.max_mean_absolute_error:
        return None
    return BodySearchCandidate(
        body_x=body_x, body_y=body_y,
        hud_x=body_x - (r.body_x - r.side_left_x),
        hud_y=body_y - (r.body_y - r.top_y),
        hp_pixels=hp_px, es_pixels=es_px, mana_pixels=mana_px,
        mean_error=mean, max_error=max_error,
    )

def search_hud_by_bodies(rgb: NDArray, config: DetectorConfig = DetectorConfig()) -> BodySearchResult:
    """Find exactly one aligned five-row HP/ES + Mana pair; ignore all frame pixels."""
    if rgb is None:
        return BodySearchResult(False, message="Пустое изображение")
    src = np.asarray(rgb)
    if src.ndim != 3 or src.shape[2] < 3 or src.size == 0:
        return BodySearchResult(False, message="Неверный формат изображения")
    image = src[:, :, :3].astype(np.int16, copy=False)
    r = config.renderer
    H, W = image.shape[:2]
    w, h = r.body_width, r.body_height
    min_x = r.body_x - r.side_left_x
    max_x = W - (r.side_right_x - r.body_x + 2)
    min_y = r.body_y - r.top_y
    max_y = H - (r.mana_y_offset + h)
    if max_x < min_x or max_y < min_y:
        return BodySearchResult(False, message="Изображение меньше пары тел полос")
    ny = max_y - min_y + 1
    hp_cost = np.zeros((ny, W), dtype=np.int32)
    mana_cost = np.zeros_like(hp_cost)
    hp_palette = np.asarray((r.es_over_hp_rows, r.hp_rows, r.es_over_empty_rows, r.empty_rows), dtype=np.int16)
    mana_palette = np.asarray((r.mana_rows, r.mana_empty_rows), dtype=np.int16)
    for j in range(h):
        hm = _min_palette_cost_map(image, hp_palette[:, j, :])
        start = min_y + j
        hp_cost += hm[start:start+ny, :]
        mm = _min_palette_cost_map(image, mana_palette[:, j, :])
        start = min_y + r.mana_y_offset + j
        mana_cost += mm[start:start+ny, :]
    prefix = np.pad(np.cumsum(hp_cost + mana_cost, axis=1, dtype=np.int64), ((0, 0), (1, 0)))
    window_cost = prefix[:, w:] - prefix[:, :-w]
    limit = config.max_mean_absolute_error * (2*h*w*3)
    possible = np.argwhere(window_cost[:, min_x:max_x+1] <= limit)
    accepted = []
    positions = []
    for yo, xo in possible:
        c = _validate_body_pair(image, min_x + int(xo), min_y + int(yo), config)
        if c is not None:
            accepted.append(c)
            positions.append((c.hud_x, c.hud_y))
    if not accepted:
        return BodySearchResult(False, message="Пара тел HP/ES + Mana не прошла проверку")

    # A one-pixel-shifted window can resemble the legal palette when the
    # adjacent scene pixel is close to a body color. Rank using body pixels
    # only; accept the best match only when its score is clearly separated.
    accepted.sort(key=lambda c: (c.mean_error, c.max_error, c.hud_y, c.hud_x))
    positions = [(c.hud_x, c.hud_y) for c in accepted]
    scores = tuple((c.hud_x, c.hud_y, round(c.mean_error, 6), c.max_error)
                   for c in accepted[:32])
    margin = None if len(accepted) == 1 else accepted[1].mean_error - accepted[0].mean_error
    if margin is not None and margin < 0.10:
        return BodySearchResult(
            detected=False, candidate_count=len(accepted),
            candidate_positions=tuple(positions[:32]), candidate_scores=scores,
            score_margin=margin,
            message=f"Неоднозначный поиск: разница качества лучших кандидатов {margin:.3f}",
        )
    return BodySearchResult(
        detected=True, candidate_count=len(accepted),
        candidate_positions=tuple(positions[:32]), candidate_scores=scores,
        candidate=accepted[0], score_margin=margin,
        message="Лучшая пара тел HP/ES + Mana однозначно подтверждена",
    )
