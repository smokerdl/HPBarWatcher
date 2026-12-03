"""Experimental geometry-aware HUD detector for the isolated visual lab."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .render_hp_es import RendererConfig


@dataclass(frozen=True)
class DetectorConfig:
    renderer: RendererConfig = RendererConfig()
    max_channel_delta: int = 36
    # Maximum RGB distance from the calibrated background-dependent lower-corner envelope.
    # Maximum per-channel neutral brightness shift outside the reference envelope.
    background_corner_brightness_margin: float = 4.0
    # Maximum residual RGB deviation after removing that neutral shift.
    background_corner_tolerance: float = 3.0
    max_mean_absolute_error: float = 12.0


@dataclass(frozen=True)
class HudDetection:
    detected: bool
    hp_percent: float | None = None
    es_percent: float | None = None
    mana_percent: float | None = None
    hp_pixels: int | None = None
    es_pixels: int | None = None
    mana_pixels: int | None = None
    x: int | None = None
    y: int | None = None
    confidence: float = 0.0
    candidate_count: int = 0
    mean_absolute_error: float | None = None
    max_channel_error: int | None = None
    message: str = "Полная пара HUD не обнаружена"


@dataclass(frozen=True)
class _Candidate:
    x: int
    y: int
    hp_pixels: int
    es_pixels: int
    mana_pixels: int
    mean_error: float
    max_error: int

def _fit_hp_es_body(body: NDArray[np.int16], r: RendererConfig):
    palette = np.asarray((r.es_over_hp_rows, r.hp_rows, r.es_over_empty_rows, r.empty_rows), dtype=np.int16)
    actual = body.astype(np.int16, copy=False)
    costs = np.abs(actual[None, :, :, :] - palette[:, :, None, :]).mean(axis=(1, 3))
    prefix = np.pad(np.cumsum(costs, axis=1), ((0, 0), (1, 0)))
    totals, width = prefix[:, -1], actual.shape[1]
    best_score, best_hp, best_es = float("inf"), 0, 0
    for hp in range(width + 1):
        for es in range(width + 1):
            shared = min(hp, es)
            score = float(prefix[0, shared])
            if hp < es:
                score += float(prefix[2, es] - prefix[2, hp] + totals[3] - prefix[3, es])
            elif es < hp:
                score += float(prefix[1, hp] - prefix[1, es] + totals[3] - prefix[3, hp])
            else:
                score += float(totals[3] - prefix[3, hp])
            if score < best_score:
                best_score, best_hp, best_es = score, hp, es

    states = np.full(width, 3, dtype=np.int8)
    shared = min(best_hp, best_es)
    states[:shared] = 0
    if best_hp < best_es:
        states[best_hp:best_es] = 2
    elif best_es < best_hp:
        states[best_es:best_hp] = 1
    expected = palette[states].transpose(1, 0, 2)
    delta = np.abs(actual - expected)
    return best_hp, best_es, expected, float(delta.mean()), int(delta.max(initial=0))


def _fit_mana_body(body: NDArray[np.int16], r: RendererConfig):
    palette = np.asarray((r.mana_rows, r.mana_empty_rows), dtype=np.int16)
    actual = body.astype(np.int16, copy=False)
    costs = np.abs(actual[None, :, :, :] - palette[:, :, None, :]).mean(axis=(1, 3))
    prefix = np.pad(np.cumsum(costs, axis=1), ((0, 0), (1, 0)))
    filled = int(np.argmin(prefix[0] + prefix[1, -1] - prefix[1]))
    states = np.ones(actual.shape[1], dtype=np.int8)
    states[:filled] = 0
    expected = palette[states].transpose(1, 0, 2)
    delta = np.abs(actual - expected)
    return filled, expected, float(delta.mean()), int(delta.max(initial=0))


def _horizontal_profile(width, split, left_color, right_color):
    expected = np.tile(np.asarray(right_color, dtype=np.int16), (width, 1))
    if split:
        expected[:split] = np.asarray(left_color, dtype=np.int16)
    return expected

def _fit_hp_es_row(row: NDArray[np.int16], row_index: int, r: RendererConfig) -> tuple[int, int]:
    """Estimate HP/ES extents from one row using that row's own palette."""
    palette = np.asarray((
        r.es_over_hp_rows[row_index],
        r.hp_rows[row_index],
        r.es_over_empty_rows[row_index],
        r.empty_rows[row_index],
    ), dtype=np.int16)
    actual = row.astype(np.int16, copy=False)
    costs = np.abs(actual[None, :, :] - palette[:, None, :]).mean(axis=2)
    prefix = np.pad(np.cumsum(costs, axis=1), ((0, 0), (1, 0)))
    totals = prefix[:, -1]
    endpoints = np.arange(actual.shape[0] + 1, dtype=np.intp)
    hp = endpoints[:, None]
    es = endpoints[None, :]
    shared = np.minimum(hp, es)

    score = prefix[0, shared]
    hp_before_es = hp < es
    es_before_hp = es < hp
    score = np.where(
        hp_before_es,
        score + prefix[2, es] - prefix[2, hp] + totals[3] - prefix[3, es],
        score,
    )
    score = np.where(
        es_before_hp,
        score + prefix[1, hp] - prefix[1, es] + totals[3] - prefix[3, hp],
        score,
    )
    score = np.where(
        hp == es,
        score + totals[3] - prefix[3, hp],
        score,
    )
    best_hp, best_es = np.unravel_index(int(np.argmin(score)), score.shape)
    return int(best_hp), int(best_es)


def _fit_mana_row(row: NDArray[np.int16], row_index: int, r: RendererConfig) -> int:
    """Estimate Mana fill from one row using its own blue/empty palette."""
    palette = np.asarray((r.mana_rows[row_index], r.mana_empty_rows[row_index]), dtype=np.int16)
    actual = row.astype(np.int16, copy=False)
    costs = np.abs(actual[None, :, :] - palette[:, None, :]).mean(axis=2)
    prefix = np.pad(np.cumsum(costs, axis=1), ((0, 0), (1, 0)))
    return int(np.argmin(prefix[0] + prefix[1, -1] - prefix[1]))



# RGB observations from three known-good full-HUD references:
# 075230, 075329 and 075559. Only the six lower outer-corner pixels use
# these background-dependent envelopes; body, rails and frame edges remain strict.
_BACKGROUND_CORNER_RGB_SAMPLES = {
    "hp_bottom_left": ((41, 32, 23), (7, 5, 6), (65, 54, 42)),
    "hp_bottom_right": ((57, 45, 32), (22, 20, 23), (62, 52, 41)),
    "hp_shadow_left": ((71, 58, 43), (7, 7, 9), (92, 76, 60)),
    "hp_shadow_right": ((94, 77, 58), (14, 12, 15), (96, 81, 66)),
    "mana_bottom_left": ((70, 57, 42), (8, 9, 13), (120, 100, 78)),
    "mana_bottom_right": ((60, 44, 28), (14, 14, 22), (84, 72, 58)),
}


def _closest_point_on_segment(point: NDArray, start: NDArray, end: NDArray) -> NDArray:
    direction = end - start
    length_squared = float(np.dot(direction, direction))
    if length_squared <= 1e-12:
        return start
    fraction = float(np.clip(np.dot(point - start, direction) / length_squared, 0.0, 1.0))
    return start + fraction * direction


def _closest_point_on_rgb_envelope(point: NDArray, samples: tuple) -> NDArray:
    """Return the closest point on the convex hull of three valid RGB samples."""
    sample_array = np.asarray(samples, dtype=np.float64)
    p = np.asarray(point, dtype=np.float64)
    a, b, c = sample_array

    candidates = [
        _closest_point_on_segment(p, a, b),
        _closest_point_on_segment(p, a, c),
        _closest_point_on_segment(p, b, c),
    ]

    ab = b - a
    ac = c - a
    coefficients = np.linalg.lstsq(
        np.column_stack((ab, ac)), p - a, rcond=None
    )[0]
    u, v = float(coefficients[0]), float(coefficients[1])
    if u >= 0.0 and v >= 0.0 and u + v <= 1.0:
        candidates.append(a + u * ab + v * ac)

    return min(candidates, key=lambda candidate: float(np.linalg.norm(p - candidate)))


def _fit_background_corner(
    point: NDArray,
    samples: tuple,
    renderer_baseline: tuple,
    brightness_margin: float,
) -> tuple[NDArray, float]:
    """Fit a corner color allowing neutral brightness shift but limiting hue residual."""
    p = np.asarray(point, dtype=np.float64)
    anchors = (
        _closest_point_on_rgb_envelope(p, samples),
        np.asarray(renderer_baseline, dtype=np.float64),
    )
    best_expected = None
    best_residual = float("inf")

    for anchor in anchors:
        delta = p - anchor
        brightness_shift = float(delta.mean())
        if abs(brightness_shift) > brightness_margin:
            continue
        expected = anchor + brightness_shift
        residual = float(np.linalg.norm(p - expected))
        if residual < best_residual:
            best_expected = expected
            best_residual = residual

    if best_expected is None:
        return np.asarray(renderer_baseline, dtype=np.float64), float("inf")
    return best_expected, best_residual


def _evaluate_candidate(rgb: NDArray[np.int16], x: int, y: int, cfg: DetectorConfig):
    r = cfg.renderer
    w = r.body_width
    body_x = x + r.body_x - r.side_left_x
    right_x = x + r.side_right_x - r.side_left_x
    hp_body_y = y + r.body_y - r.top_y
    hp_bottom_y = y + r.bottom_y - r.top_y
    hp_shadow_y = y + r.bottom_shadow_y - r.top_y
    mana_top_y = y + r.mana_y_offset
    mana_body_y = mana_top_y + r.body_y - r.top_y
    mana_bottom_y = mana_top_y + r.bottom_y - r.top_y

    hp_body = rgb[hp_body_y:hp_body_y+r.body_height, body_x:body_x+w, :]
    mana_body = rgb[mana_body_y:mana_body_y+r.body_height, body_x:body_x+w, :]
    shape = (r.body_height, w, 3)
    if hp_body.shape != shape or mana_body.shape != shape:
        return None
    hp_px, es_px, hp_exp, _, hp_max = _fit_hp_es_body(hp_body, r)
    mana_px, mana_exp, _, mana_max = _fit_mana_body(mana_body, r)

    # A boundary must be identical in all five rows. Partial-row occluders
    # can otherwise leave a plausible aggregate fit with a shifted endpoint.
    hp_row_fits = [_fit_hp_es_row(hp_body[j], j, r) for j in range(r.body_height)]
    mana_row_fits = [_fit_mana_row(mana_body[j], j, r) for j in range(r.body_height)]
    if len(set(hp_row_fits)) != 1 or len(set(mana_row_fits)) != 1:
        return None
    if hp_row_fits[0] != (hp_px, es_px) or mana_row_fits[0] != mana_px:
        return None

    actuals, expecteds = [], []
    background_corner_observations = []

    def add(a, e):
        a = np.asarray(a, dtype=np.int16).reshape(-1, 3)
        e = np.asarray(e, dtype=np.int16).reshape(-1, 3)
        if a.shape != e.shape:
            raise ValueError("HUD template shape mismatch")
        actuals.append(a)
        expecteds.append(e)

    def add_background_corner(a, sample_key, renderer_baseline):
        a = np.asarray(a, dtype=np.int16).reshape(-1, 3)
        if a.shape != (1, 3):
            raise ValueError("A background-sensitive corner must be exactly one pixel")
        background_corner_observations.append(
            (a[0], _BACKGROUND_CORNER_RGB_SAMPLES[sample_key], renderer_baseline)
        )

    add(hp_body, hp_exp)
    add(mana_body, mana_exp)

    # HP/ES edges follow the fitted ES extent.
    add(rgb[y, body_x:body_x+w, :],
        _horizontal_profile(w, es_px, r.top_frame_es, r.top_frame_dark))
    add(rgb[hp_bottom_y, body_x:body_x+w, :],
        _horizontal_profile(w, es_px, r.bottom_frame_es, r.bottom_frame))
    # Mana uses its own upper and lower frame colors.
    add(rgb[mana_top_y, body_x:body_x+w, :], _horizontal_profile(w, mana_px, r.mana_top_frame, r.mana_empty_top_frame))
    add(rgb[mana_bottom_y, body_x:body_x+w, :], np.tile(r.mana_bottom_frame, (w, 1)))

    # Separate left/right body profiles for HP and Mana.
    add(rgb[hp_body_y:hp_body_y+r.body_height, x:x+2, :], r.left_side_rows)
    add(rgb[hp_body_y:hp_body_y+r.body_height, right_x:right_x+2, :], r.right_side_rows)
    add(rgb[mana_body_y:mana_body_y+r.body_height, x:x+2, :], r.mana_left_side_rows)
    add(rgb[mana_body_y:mana_body_y+r.body_height, right_x:right_x+2, :], r.mana_right_side_rows)
    # HP/ES top corners remain strict. Lower outer pixels whose shading changes
    # with the background are checked against the three-reference RGB envelope.
    add(rgb[y, x:x+2, :], r.top_left_corner)
    add(rgb[y, right_x:right_x+2, :], r.top_right_corner)

    add_background_corner(rgb[hp_bottom_y, x:x+1, :], "hp_bottom_left", r.bottom_left_corner[0])
    add(rgb[hp_bottom_y, x+1:x+2, :], r.bottom_left_corner[1:])
    add(rgb[hp_bottom_y, right_x:right_x+1, :], r.bottom_right_corner[:1])
    add_background_corner(rgb[hp_bottom_y, right_x+1:right_x+2, :], "hp_bottom_right", r.bottom_right_corner[1])

    # HP has a shadow row; Mana deliberately does not.
    if r.draw_bottom_shadow:
        add(rgb[hp_shadow_y, body_x:body_x+w, :], np.tile(r.bottom_shadow, (w, 1)))
        add_background_corner(rgb[hp_shadow_y, x:x+1, :], "hp_shadow_left", r.shadow_left_corner[0])
        add(rgb[hp_shadow_y, x+1:x+2, :], r.shadow_left_corner[1:])
        add(rgb[hp_shadow_y, right_x:right_x+1, :], r.shadow_right_corner[:1])
        add_background_corner(rgb[hp_shadow_y, right_x+1:right_x+2, :], "hp_shadow_right", r.shadow_right_corner[1])
    # Mana top corners remain strict; only its lower outer pixels use the envelope.
    add(rgb[mana_top_y, x:x+2, :], r.mana_top_left_corner)
    add(rgb[mana_top_y, right_x:right_x+2, :], r.mana_top_right_corner)
    add_background_corner(rgb[mana_bottom_y, x:x+1, :], "mana_bottom_left", r.mana_bottom_left_corner[0])
    add(rgb[mana_bottom_y, x+1:x+2, :], r.mana_bottom_left_corner[1:])
    add(rgb[mana_bottom_y, right_x:right_x+1, :], r.mana_bottom_right_corner[:1])
    add_background_corner(rgb[mana_bottom_y, right_x+1:right_x+2, :], "mana_bottom_right", r.mana_bottom_right_corner[1])

    strict_delta = np.abs(np.concatenate(actuals) - np.concatenate(expecteds))
    corner_actual = np.asarray(
        [observation[0] for observation in background_corner_observations],
        dtype=np.float64,
    )
    corner_fits = [
        _fit_background_corner(
            observation[0],
            observation[1],
            observation[2],
            cfg.background_corner_brightness_margin,
        )
        for observation in background_corner_observations
    ]
    corner_expected = np.asarray([fit[0] for fit in corner_fits], dtype=np.float64)
    corner_delta = np.abs(corner_actual - corner_expected)
    corner_distances = np.asarray([fit[1] for fit in corner_fits], dtype=np.float64)

    total_channels = strict_delta.size + corner_delta.size
    mean_error = float((strict_delta.sum() + corner_delta.sum()) / total_channels)
    normal_max_error = int(strict_delta.max(initial=0))
    corner_max_channel_error = int(np.ceil(corner_delta.max(initial=0)))
    corner_max_distance = float(corner_distances.max(initial=0.0))
    max_error = max(normal_max_error, corner_max_channel_error)

    if corner_max_distance > cfg.background_corner_tolerance:
        return None
    if max(hp_max, mana_max, normal_max_error) > cfg.max_channel_delta:
        return None
    if mean_error > cfg.max_mean_absolute_error:
        return None
    return _Candidate(x, y, hp_px, es_px, mana_px, mean_error, max_error)


def detect_hud(rgb: NDArray, config: DetectorConfig = DetectorConfig()) -> HudDetection:
    """Find one complete HUD; rejected frames contain no resource percentages."""
    if rgb is None:
        return HudDetection(False, message="Пустое изображение")
    image = np.asarray(rgb)
    if image.ndim != 3 or image.shape[2] < 3 or image.size == 0:
        return HudDetection(False, message="Неверный формат изображения")
    image = image[:, :, :3].astype(np.int16, copy=False)
    r = config.renderer
    height, width_px = image.shape[:2]
    outer_width = r.side_right_x - r.side_left_x + 2
    required_height = r.bottom_y - r.top_y + r.mana_y_offset + 1
    if height < required_height or width_px < outer_width:
        return HudDetection(False, message="Изображение меньше полной геометрии HUD")
    max_x, max_y = width_px - outer_width, height - required_height
    anchor_a = np.asarray(r.top_left_corner[0], dtype=np.int16)
    anchor_b = np.asarray(r.top_left_corner[1], dtype=np.int16)
    candidates = []
    for y in range(max_y + 1):
        xs = np.arange(max_x + 1, dtype=np.intp)
        da = np.abs(image[y, xs, :] - anchor_a)
        db = np.abs(image[y, xs + 1, :] - anchor_b)
        mask = (da.max(axis=1) <= config.max_channel_delta)
        mask &= db.max(axis=1) <= config.max_channel_delta
        for x in xs[mask].tolist():
            found = _evaluate_candidate(image, int(x), y, config)
            if found is not None:
                candidates.append(found)
    if not candidates:
        return HudDetection(False, message="Полная геометрия HP/ES + Mana не прошла проверку")
    if len(candidates) != 1:
        return HudDetection(
            False,
            candidate_count=len(candidates),
            message=f"Кадр неоднозначен: допустимых HUD-кандидатов — {len(candidates)}",
        )
    c = candidates[0]
    confidence = max(0.0, min(1.0, 1.0 - c.mean_error / config.max_mean_absolute_error))
    return HudDetection(
        detected=True,
        hp_percent=round(c.hp_pixels / r.body_width * 100.0, 1),
        es_percent=round(c.es_pixels / r.body_width * 100.0, 1),
        mana_percent=round(c.mana_pixels / r.body_width * 100.0, 1),
        hp_pixels=c.hp_pixels,
        es_pixels=c.es_pixels,
        mana_pixels=c.mana_pixels,
        x=c.x,
        y=c.y,
        confidence=round(confidence, 3),
        candidate_count=1,
        mean_absolute_error=round(c.mean_error, 3),
        max_channel_error=c.max_error,
        message="Полная геометрия HUD подтверждена",
    )
