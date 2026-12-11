"""Production body-only HUD detector for aligned HP/ES and Mana bars.

The detector intentionally reads only the two five-row resource bodies. It
does not inspect frames, rails, corners, shadows, or screen-history tracking.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class HUDTemplateConfig:
    """Calibrated row palettes and relative body geometry for the HUD."""

    body_x: int = 10
    body_y: int = 9
    body_width: int = 82
    body_height: int = 5
    side_left_x: int = 8
    side_right_x: int = 92
    top_y: int = 8
    mana_y_offset: int = 8

    hp_rows: tuple[tuple[int, int, int], ...] = (
        (29, 97, 35), (31, 142, 45), (29, 141, 45),
        (30, 100, 37), (27, 73, 30),
    )
    empty_rows: tuple[tuple[int, int, int], ...] = (
        (52, 27, 20), (46, 24, 17), (39, 18, 14),
        (31, 17, 13), (28, 15, 10),
    )
    es_over_hp_rows: tuple[tuple[int, int, int], ...] = (
        (138, 201, 177), (75, 159, 88), (56, 149, 69),
        (81, 130, 95), (135, 194, 177),
    )
    es_over_empty_rows: tuple[tuple[int, int, int], ...] = (
        (144, 183, 175), (82, 81, 78), (62, 57, 55),
        (82, 90, 89), (135, 184, 175),
    )
    mana_rows: tuple[tuple[int, int, int], ...] = (
        (24, 63, 149), (29, 74, 180), (24, 65, 143),
        (18, 51, 116), (22, 32, 77),
    )
    mana_empty_rows: tuple[tuple[int, int, int], ...] = (
        (50, 26, 19), (43, 22, 16), (36, 18, 14),
        (29, 15, 12), (37, 22, 17),
    )

    def __post_init__(self) -> None:
        palettes = (
            self.hp_rows,
            self.empty_rows,
            self.es_over_hp_rows,
            self.es_over_empty_rows,
            self.mana_rows,
            self.mana_empty_rows,
        )
        if self.body_width < 1 or self.body_height < 1:
            raise ValueError("HUD body dimensions must be positive")
        if any(len(palette) != self.body_height for palette in palettes):
            raise ValueError("Every HUD body palette must match body_height")
        if self.mana_y_offset < self.body_height:
            raise ValueError("Mana body must not vertically overlap HP/ES body")


@dataclass(frozen=True)
class HUDSearchConfig:
    renderer: HUDTemplateConfig | object = field(default_factory=HUDTemplateConfig)
    max_channel_delta: int = 36
    max_mean_absolute_error: float = 12.0
    ambiguity_margin: float = 0.08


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
    # Rejection is the safe default when a frame contains no confirmed HUD.
    detected: bool = False
    candidate_count: int = 0
    candidate_positions: tuple[tuple[int, int], ...] = ()
    candidate_scores: tuple[tuple[int, int, float, int], ...] = ()
    candidate: BodySearchCandidate | None = None
    score_margin: float | None = None
    message: str = "HUD \u043d\u0435 \u043e\u0431\u043d\u0430\u0440\u0443\u0436\u0435\u043d: \u0442\u0435\u043b\u0430 HP/ES \u0438 Mana \u043d\u0435 \u043d\u0430\u0439\u0434\u0435\u043d\u044b"

    @property
    def hp_pixels(self) -> int | None:
        return None if self.candidate is None else self.candidate.hp_pixels

    @property
    def es_pixels(self) -> int | None:
        return None if self.candidate is None else self.candidate.es_pixels

    @property
    def mana_pixels(self) -> int | None:
        return None if self.candidate is None else self.candidate.mana_pixels


def scaled_hud_template(bar_width_px: int) -> HUDTemplateConfig:
    """Scale horizontal HUD geometry while retaining calibrated row profiles.

    This mirrors the application's established resolution-scaling contract:
    the full inner bar width is scaled from the 82 px calibration, while the
    five scan rows and the vertical separation remain in captured pixels.
    """
    width = max(20, min(240, int(bar_width_px)))
    ratio = width / 82.0
    left_x = int(round(8 * ratio))
    left_body_margin = max(1, int(round(2 * ratio)))
    body_x = left_x + left_body_margin
    return replace(
        HUDTemplateConfig(),
        body_x=body_x,
        body_width=width,
        side_left_x=left_x,
        side_right_x=body_x + width,
    )


def _min_palette_cost_map(
    image: NDArray[np.int16],
    palette: NDArray[np.int16],
) -> NDArray[np.int32]:
    delta = np.abs(image[:, :, None, :] - palette[None, None, :, :])
    return delta.sum(axis=3).min(axis=2).astype(np.int32, copy=False)


def _fit_hp_es_body(
    body: NDArray[np.int16],
    renderer: object,
) -> tuple[int, int, NDArray[np.int16], float, int]:
    palette = np.asarray(
        (
            renderer.es_over_hp_rows,
            renderer.hp_rows,
            renderer.es_over_empty_rows,
            renderer.empty_rows,
        ),
        dtype=np.int16,
    )
    actual = body.astype(np.int16, copy=False)
    costs = np.abs(actual[None, :, :, :] - palette[:, :, None, :]).mean(axis=(1, 3))
    prefix = np.concatenate((np.zeros((costs.shape[0], 1), dtype=costs.dtype), np.cumsum(costs, axis=1)), axis=1)
    totals, width = prefix[:, -1], actual.shape[1]
    # Evaluate every (HP, ES) fill endpoint pair in NumPy rather than a
    # Python O(width?) nested loop. The formula and row-major tie-breaking
    # are identical to the original exhaustive search.
    endpoints = np.arange(width + 1, dtype=np.intp)
    hp = endpoints[:, None]
    es = endpoints[None, :]
    shared = np.minimum(hp, es)

    scores = prefix[0, shared]
    scores = np.where(
        hp < es,
        scores + prefix[2, es] - prefix[2, hp] + totals[3] - prefix[3, es],
        scores,
    )
    scores = np.where(
        es < hp,
        scores + prefix[1, hp] - prefix[1, es] + totals[3] - prefix[3, hp],
        scores,
    )
    scores = np.where(
        hp == es,
        scores + totals[3] - prefix[3, hp],
        scores,
    )
    best_hp, best_es = np.unravel_index(int(np.argmin(scores)), scores.shape)

    states = np.full(width, 3, dtype=np.int8)
    shared = min(best_hp, best_es)
    states[:shared] = 0
    if best_hp < best_es:
        states[best_hp:best_es] = 2
    elif best_es < best_hp:
        states[best_es:best_hp] = 1
    expected = palette[states].transpose(1, 0, 2)
    delta = np.abs(actual - expected)
    return (
        best_hp,
        best_es,
        expected,
        float(delta.mean()),
        int(delta.max(initial=0)),
    )


def _fit_mana_body(
    body: NDArray[np.int16],
    renderer: object,
) -> tuple[int, NDArray[np.int16], float, int]:
    palette = np.asarray((renderer.mana_rows, renderer.mana_empty_rows), dtype=np.int16)
    actual = body.astype(np.int16, copy=False)
    costs = np.abs(actual[None, :, :, :] - palette[:, :, None, :]).mean(axis=(1, 3))
    prefix = np.concatenate((np.zeros((costs.shape[0], 1), dtype=costs.dtype), np.cumsum(costs, axis=1)), axis=1)
    filled = int(np.argmin(prefix[0] + prefix[1, -1] - prefix[1]))
    states = np.ones(actual.shape[1], dtype=np.int8)
    states[:filled] = 0
    expected = palette[states].transpose(1, 0, 2)
    delta = np.abs(actual - expected)
    return (
        filled,
        expected,
        float(delta.mean()),
        int(delta.max(initial=0)),
    )


def _fit_hp_es_row(row: NDArray[np.int16], row_index: int, renderer: object) -> tuple[int, int]:
    """Estimate HP/ES extents with a fast unique-minimum path.

    Integer prefix sums find the mathematical optimum in O(width). If more
    than one endpoint pair has the same exact integer score, fall back to the
    original float matrix expression so its historical rounding and
    row-major tie-breaking remain byte-for-byte compatible.
    """
    palette = np.asarray(
        (
            renderer.es_over_hp_rows[row_index],
            renderer.hp_rows[row_index],
            renderer.es_over_empty_rows[row_index],
            renderer.empty_rows[row_index],
        ),
        dtype=np.int16,
    )
    actual = row.astype(np.int16, copy=False)
    integer_costs = np.abs(
        actual[None, :, :] - palette[:, None, :]
    ).sum(axis=2, dtype=np.int64)
    integer_prefix = np.concatenate(
        (
            np.zeros((4, 1), dtype=np.int64),
            np.cumsum(integer_costs, axis=1, dtype=np.int64),
        ),
        axis=1,
    )
    totals = integer_prefix[:, -1]
    width = actual.shape[0]
    endpoints = np.arange(width + 1, dtype=np.int64)

    # HP < ES:
    # score(i,j) = (P0-P2)[i] + (P2-P3)[j] + total3, i < j.
    a = integer_prefix[0] - integer_prefix[2]
    b = integer_prefix[2] - integer_prefix[3]
    hp_for_es = np.zeros(width + 1, dtype=np.int64)
    count_hp_for_es = np.zeros(width + 1, dtype=np.int64)
    score_hp_lt_es = np.full(
        width + 1, np.iinfo(np.int64).max, dtype=np.int64
    )
    best_value = int(a[0])
    best_index = 0
    best_count = 1
    for es in range(1, width + 1):
        hp_for_es[es] = best_index
        count_hp_for_es[es] = best_count
        score_hp_lt_es[es] = best_value + int(b[es]) + int(totals[3])
        if int(a[es]) < best_value:
            best_value = int(a[es])
            best_index = es
            best_count = 1
        elif int(a[es]) == best_value:
            best_count += 1

    # ES < HP:
    # score(i,j) = (P0-P1)[j] + (P1-P3)[i] + total3, j < i.
    c = integer_prefix[0] - integer_prefix[1]
    d = integer_prefix[1] - integer_prefix[3]
    es_for_hp = np.zeros(width + 1, dtype=np.int64)
    count_es_for_hp = np.zeros(width + 1, dtype=np.int64)
    score_es_lt_hp = np.full(
        width + 1, np.iinfo(np.int64).max, dtype=np.int64
    )
    best_value = int(c[0])
    best_index = 0
    best_count = 1
    for hp in range(1, width + 1):
        es_for_hp[hp] = best_index
        count_es_for_hp[hp] = best_count
        score_es_lt_hp[hp] = best_value + int(d[hp]) + int(totals[3])
        if int(c[hp]) < best_value:
            best_value = int(c[hp])
            best_index = hp
            best_count = 1
        elif int(c[hp]) == best_value:
            best_count += 1

    # HP == ES.
    score_equal = integer_prefix[0] + totals[3] - integer_prefix[3]

    hp_candidates = np.concatenate(
        (endpoints, hp_for_es[1:], endpoints[1:])
    )
    es_candidates = np.concatenate(
        (endpoints, endpoints[1:], es_for_hp[1:])
    )
    scores = np.concatenate(
        (score_equal, score_hp_lt_es[1:], score_es_lt_hp[1:])
    )
    best_score = int(scores.min())

    # Detect every mathematical optimum, including ties hidden inside a
    # prefix minimum for a fixed longer endpoint.
    optimum_count = int(np.count_nonzero(score_equal == best_score))
    lt_best = score_hp_lt_es[1:] == best_score
    optimum_count += int(count_hp_for_es[1:][lt_best].sum())
    gt_best = score_es_lt_hp[1:] == best_score
    optimum_count += int(count_es_for_hp[1:][gt_best].sum())

    if optimum_count == 1:
        best = int(np.flatnonzero(scores == best_score)[0])
        return int(hp_candidates[best]), int(es_candidates[best])

    # Exact compatibility fallback for tied minima. Keep the original
    # float64 expression order rather than imposing a new tie-break.
    float_costs = np.abs(
        actual[None, :, :] - palette[:, None, :]
    ).mean(axis=2)
    prefix = np.concatenate(
        (
            np.zeros((4, 1), dtype=float_costs.dtype),
            np.cumsum(float_costs, axis=1),
        ),
        axis=1,
    )
    float_totals = prefix[:, -1]
    hp_endpoints = np.arange(width + 1, dtype=np.intp)
    hp_grid = hp_endpoints[:, None]
    es_grid = hp_endpoints[None, :]
    shared = np.minimum(hp_grid, es_grid)

    score = prefix[0, shared]
    score = np.where(
        hp_grid < es_grid,
        score + prefix[2, es_grid] - prefix[2, hp_grid]
        + float_totals[3] - prefix[3, es_grid],
        score,
    )
    score = np.where(
        es_grid < hp_grid,
        score + prefix[1, hp_grid] - prefix[1, es_grid]
        + float_totals[3] - prefix[3, hp_grid],
        score,
    )
    score = np.where(
        hp_grid == es_grid,
        score + float_totals[3] - prefix[3, hp_grid],
        score,
    )
    best_hp, best_es = np.unravel_index(int(np.argmin(score)), score.shape)
    return int(best_hp), int(best_es)


def _fit_mana_row(row: NDArray[np.int16], row_index: int, renderer: object) -> int:
    palette = np.asarray(
        (renderer.mana_rows[row_index], renderer.mana_empty_rows[row_index]),
        dtype=np.int16,
    )
    actual = row.astype(np.int16, copy=False)
    costs = np.abs(actual[None, :, :] - palette[:, None, :]).mean(axis=2)
    prefix = np.concatenate((np.zeros((costs.shape[0], 1), dtype=costs.dtype), np.cumsum(costs, axis=1)), axis=1)
    return int(np.argmin(prefix[0] + prefix[1, -1] - prefix[1]))


def _expected_hp_es_body(
    renderer: object,
    width: int,
    hp_pixels: int,
    es_pixels: int,
) -> NDArray[np.int16]:
    palette = np.asarray(
        (
            renderer.es_over_hp_rows,
            renderer.hp_rows,
            renderer.es_over_empty_rows,
            renderer.empty_rows,
        ),
        dtype=np.int16,
    )
    states = np.full(width, 3, dtype=np.int8)
    shared = min(hp_pixels, es_pixels)
    states[:shared] = 0
    if hp_pixels < es_pixels:
        states[hp_pixels:es_pixels] = 2
    elif es_pixels < hp_pixels:
        states[es_pixels:hp_pixels] = 1
    return palette[states].transpose(1, 0, 2)


def _fit_hp_es_body_with_row_consensus(
    body: NDArray[np.int16],
    renderer: object,
) -> tuple[int, int, NDArray[np.int16]] | None:
    """Fit HP/ES rows, tolerating one ambiguous row only with full-body proof.

    Normally all five rows must independently choose identical HP/ES endpoints.
    A single outlier is accepted only when the other four rows agree AND the
    exhaustive full-body score independently selects that same pair. The final
    per-pixel max/mean error checks still include every row.
    """
    height, width = body.shape[:2]
    row_fits = tuple(
        _fit_hp_es_row(body[row], row, renderer) for row in range(height)
    )
    consensus = max(set(row_fits), key=row_fits.count)
    if row_fits.count(consensus) < height - 1:
        return None

    if len(set(row_fits)) == 1:
        hp_pixels, es_pixels = consensus
        expected = _expected_hp_es_body(
            renderer, width, hp_pixels, es_pixels
        )
        return hp_pixels, es_pixels, expected

    hp_pixels, es_pixels, expected, _mean_error, _max_error = _fit_hp_es_body(
        body, renderer
    )
    if (hp_pixels, es_pixels) != consensus:
        return None
    return hp_pixels, es_pixels, expected


def _validate_body_pair(
    image: NDArray[np.int16],
    body_x: int,
    body_y: int,
    config: HUDSearchConfig,
) -> BodySearchCandidate | None:
    renderer = config.renderer
    width, height = renderer.body_width, renderer.body_height
    hp = image[body_y:body_y + height, body_x:body_x + width, :]
    mana_y = body_y + renderer.mana_y_offset
    mana = image[mana_y:mana_y + height, body_x:body_x + width, :]
    expected_shape = (height, width, 3)
    if hp.shape != expected_shape or mana.shape != expected_shape:
        return None

    hp_fit = _fit_hp_es_body_with_row_consensus(hp, renderer)
    mana_rows = tuple(_fit_mana_row(mana[row], row, renderer) for row in range(height))
    if hp_fit is None or len(set(mana_rows)) != 1:
        return None

    hp_px, es_px, hp_expected = hp_fit
    mana_px = mana_rows[0]

    mana_palette = np.asarray(
        (renderer.mana_rows, renderer.mana_empty_rows),
        dtype=np.int16,
    )
    mana_states = np.ones(width, dtype=np.int8)
    mana_states[:mana_px] = 0
    mana_expected = mana_palette[mana_states].transpose(1, 0, 2)

    hp_delta = np.abs(hp - hp_expected)
    mana_delta = np.abs(mana - mana_expected)
    mean_error = float(
        (hp_delta.sum(dtype=np.int64) + mana_delta.sum(dtype=np.int64))
        / (2 * height * width * 3)
    )
    max_error = int(max(hp_delta.max(initial=0), mana_delta.max(initial=0)))
    if max_error > config.max_channel_delta or mean_error > config.max_mean_absolute_error:
        return None

    return BodySearchCandidate(
        body_x=body_x,
        body_y=body_y,
        hud_x=body_x - (renderer.body_x - renderer.side_left_x),
        hud_y=body_y - (renderer.body_y - renderer.top_y),
        hp_pixels=hp_px,
        es_pixels=es_px,
        mana_pixels=mana_px,
        mean_error=mean_error,
        max_error=max_error,
    )





def _validate_body_pairs_batch(
    image: NDArray[np.int16],
    body_xs: NDArray[np.intp],
    body_ys: NDArray[np.intp],
    config: HUDSearchConfig,
    *,
    batch_size: int = 64,
) -> list[BodySearchCandidate]:
    """Validate candidate windows in batches using vectorized row fits.

    Every five-row profile is still checked independently and all five rows
    must select identical HP/ES and Mana endpoints. Batching removes hundreds
    of repeated Python/NumPy dispatches per screen frame without weakening
    any acceptance condition.
    """
    renderer = config.renderer
    width, height = renderer.body_width, renderer.body_height
    count = int(len(body_xs))
    if count == 0:
        return []

    rows = np.arange(height, dtype=np.intp)
    cols = np.arange(width, dtype=np.intp)
    endpoints = np.arange(width + 1, dtype=np.intp)
    hp_endpoints = endpoints[None, :, None]
    es_endpoints = endpoints[None, None, :]
    shared = np.minimum(endpoints[:, None], endpoints[None, :])
    hp_palette = np.asarray(
        (
            renderer.es_over_hp_rows,
            renderer.hp_rows,
            renderer.es_over_empty_rows,
            renderer.empty_rows,
        ),
        dtype=np.int16,
    )
    mana_palette = np.asarray(
        (renderer.mana_rows, renderer.mana_empty_rows),
        dtype=np.int16,
    )

    output: list[BodySearchCandidate] = []
    for offset in range(0, count, batch_size):
        xs = body_xs[offset:offset + batch_size]
        ys = body_ys[offset:offset + batch_size]
        n = len(xs)
        hp_y = ys[:, None, None] + rows[None, :, None]
        x = xs[:, None, None] + cols[None, None, :]
        hp_bodies = image[hp_y, x, :]
        mana_y = hp_y + renderer.mana_y_offset
        mana_bodies = image[mana_y, x, :]

        # Progressively discard candidate positions as soon as a row
        # disagrees with the first row or already violates the full-body
        # error bounds. This is equivalent to the final aggregate checks:
        # rejected rows cannot be cancelled by later rows.
        active = np.arange(n, dtype=np.intp)
        first_hp: NDArray[np.intp] | None = None
        first_es: NDArray[np.intp] | None = None
        first_mana: NDArray[np.intp] | None = None
        error_sums = np.zeros(n, dtype=np.int64)
        max_errors = np.zeros(n, dtype=np.int16)
        hp_es_fallback_indices: list[int] = []
        mean_error_limit = (
            config.max_mean_absolute_error * (2 * height * width * 3)
        )

        for row_index in range(height):
            actual = hp_bodies[active, row_index, :, :]
            palette = hp_palette[:, row_index, :]
            costs = np.abs(
                actual[:, None, :, :] - palette[None, :, None, :]
            ).mean(axis=3)
            prefix = np.pad(
                np.cumsum(costs, axis=2),
                ((0, 0), (0, 0), (1, 0)),
            )
            totals = prefix[:, :, -1]
            current_n = len(active)

            score = prefix[:, 0, :][:, shared]
            score = np.where(
                hp_endpoints < es_endpoints,
                score
                + prefix[:, 2, :][:, None, :]
                - prefix[:, 2, :][:, :, None]
                + totals[:, 3, None, None]
                - prefix[:, 3, :][:, None, :],
                score,
            )
            score = np.where(
                es_endpoints < hp_endpoints,
                score
                + prefix[:, 1, :][:, :, None]
                - prefix[:, 1, :][:, None, :]
                + totals[:, 3, None, None]
                - prefix[:, 3, :][:, :, None],
                score,
            )
            score = np.where(
                hp_endpoints == es_endpoints,
                score
                + totals[:, 3, None, None]
                - prefix[:, 3, :][:, :, None],
                score,
            )
            best = np.argmin(score.reshape(current_n, -1), axis=1)
            hp_fill = (best // (width + 1)).astype(np.intp)
            es_fill = (best % (width + 1)).astype(np.intp)

            actual_mana = mana_bodies[active, row_index, :, :]
            mana_costs = np.abs(
                actual_mana[:, None, :, :]
                - mana_palette[:, row_index, :][None, :, None, :]
            ).mean(axis=3)
            mana_prefix = np.pad(
                np.cumsum(mana_costs, axis=2),
                ((0, 0), (0, 0), (1, 0)),
            )
            mana_scores = (
                mana_prefix[:, 0, :]
                + mana_prefix[:, 1, -1, None]
                - mana_prefix[:, 1, :]
            )
            mana_fill = np.argmin(mana_scores, axis=1).astype(np.intp)

            if row_index == 0:
                first_hp = np.zeros(n, dtype=np.intp)
                first_es = np.zeros(n, dtype=np.intp)
                first_mana = np.zeros(n, dtype=np.intp)
                first_hp[active] = hp_fill
                first_es[active] = es_fill
                first_mana[active] = mana_fill
            else:
                assert first_hp is not None and first_es is not None and first_mana is not None
                hp_consistent = (
                    (hp_fill == first_hp[active])
                    & (es_fill == first_es[active])
                )
                mana_consistent = mana_fill == first_mana[active]
                # Mana remains strict. One ambiguous HP/ES row can take the
                # narrow scalar fallback, which requires a 4/5 row majority
                # and the same optimum from the complete five-row body.
                use_hp_es_fallback = (~hp_consistent) & mana_consistent
                if np.any(use_hp_es_fallback):
                    hp_es_fallback_indices.extend(
                        int(index) for index in active[use_hp_es_fallback]
                    )
                consistent = hp_consistent & mana_consistent
                active = active[consistent]
                hp_fill = hp_fill[consistent]
                es_fill = es_fill[consistent]
                mana_fill = mana_fill[consistent]
                actual = actual[consistent]
                actual_mana = actual_mana[consistent]
                if active.size == 0:
                    break

            m_active = len(active)
            hp_states_row = np.full((m_active, width), 3, dtype=np.int8)
            shared_row = np.minimum(hp_fill, es_fill)
            hp_states_row[cols[None, :] < shared_row[:, None]] = 0
            hp_states_row[
                (hp_fill < es_fill)[:, None]
                & (cols[None, :] >= hp_fill[:, None])
                & (cols[None, :] < es_fill[:, None])
            ] = 2
            hp_states_row[
                (es_fill < hp_fill)[:, None]
                & (cols[None, :] >= es_fill[:, None])
                & (cols[None, :] < hp_fill[:, None])
            ] = 1
            expected_hp_row = palette[hp_states_row]
            hp_delta_row = np.abs(actual - expected_hp_row)

            mana_states_row = np.ones((m_active, width), dtype=np.int8)
            mana_states_row[cols[None, :] < mana_fill[:, None]] = 0
            expected_mana_row = mana_palette[:, row_index, :][mana_states_row]
            mana_delta_row = np.abs(actual_mana - expected_mana_row)

            row_error_sum = (
                hp_delta_row.sum(axis=(1, 2), dtype=np.int64)
                + mana_delta_row.sum(axis=(1, 2), dtype=np.int64)
            )
            row_max_error = np.maximum(
                hp_delta_row.max(axis=(1, 2)),
                mana_delta_row.max(axis=(1, 2)),
            )
            error_sums[active] += row_error_sum
            max_errors[active] = np.maximum(
                max_errors[active], row_max_error
            )
            quality_ok = (
                (max_errors[active] <= config.max_channel_delta)
                & (error_sums[active] <= mean_error_limit)
            )
            active = active[quality_ok]
            if active.size == 0:
                break

        for fallback_index in hp_es_fallback_indices:
            candidate = _validate_body_pair(
                image,
                int(xs[fallback_index]),
                int(ys[fallback_index]),
                config,
            )
            if candidate is not None:
                output.append(candidate)

        if active.size == 0:
            continue

        assert first_hp is not None and first_es is not None and first_mana is not None
        local_indices = active
        hp_px = first_hp[local_indices]
        es_px = first_es[local_indices]
        mana_px = first_mana[local_indices]
        mean_errors = error_sums[local_indices] / (2 * height * width * 3)
        candidate_max_errors = max_errors[local_indices]

        for local_index in range(len(local_indices)):
            candidate_index = int(local_indices[local_index])
            body_x = int(xs[candidate_index])
            body_y = int(ys[candidate_index])
            output.append(
                BodySearchCandidate(
                    body_x=body_x,
                    body_y=body_y,
                    hud_x=body_x - (renderer.body_x - renderer.side_left_x),
                    hud_y=body_y - (renderer.body_y - renderer.top_y),
                    hp_pixels=int(hp_px[local_index]),
                    es_pixels=int(es_px[local_index]),
                    mana_pixels=int(mana_px[local_index]),
                    mean_error=float(mean_errors[local_index]),
                    max_error=int(candidate_max_errors[local_index]),
                )
            )
    return output

def _component_fit_errors(
    image: NDArray[np.int16],
    body_x: int,
    body_y: int,
    config: HUDSearchConfig,
) -> tuple[float | None, float | None]:
    renderer = config.renderer
    width, height = renderer.body_width, renderer.body_height
    hp = image[body_y:body_y + height, body_x:body_x + width, :]
    mana_y = body_y + renderer.mana_y_offset
    mana = image[mana_y:mana_y + height, body_x:body_x + width, :]
    expected_shape = (height, width, 3)
    if hp.shape != expected_shape or mana.shape != expected_shape:
        return None, None

    hp_fit = _fit_hp_es_body_with_row_consensus(hp, renderer)
    mana_rows = tuple(_fit_mana_row(mana[row], row, renderer) for row in range(height))

    hp_error = None
    if hp_fit is not None:
        _hp_px, _es_px, expected = hp_fit
        hp_error = float(np.abs(hp - expected).mean())

    mana_error = None
    if len(set(mana_rows)) == 1:
        mana_px = mana_rows[0]
        palette = np.asarray((renderer.mana_rows, renderer.mana_empty_rows), dtype=np.int16)
        states = np.ones(width, dtype=np.int8)
        states[:mana_px] = 0
        expected = palette[states].transpose(1, 0, 2)
        mana_error = float(np.abs(mana - expected).mean())

    return hp_error, mana_error


def _has_independent_body_alignment(
    image: NDArray[np.int16],
    candidate: BodySearchCandidate,
    config: HUDSearchConfig,
    component_cache: dict[tuple[int, int], tuple[float | None, float | None]] | None = None,
) -> bool:
    """Require each bar to independently prefer the candidate's exact position."""
    hp_scores: list[tuple[int, int, float]] = []
    mana_scores: list[tuple[int, int, float]] = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            body_x = candidate.body_x + dx
            body_y = candidate.body_y + dy
            position = (body_x, body_y)
            if component_cache is not None and position in component_cache:
                hp_error, mana_error = component_cache[position]
            else:
                hp_error, mana_error = _component_fit_errors(image, body_x, body_y, config)
                if component_cache is not None:
                    component_cache[position] = (hp_error, mana_error)
            if hp_error is not None:
                hp_scores.append((body_x, body_y, hp_error))
            if mana_error is not None:
                mana_scores.append((body_x, body_y, mana_error))

    if not hp_scores or not mana_scores:
        return False

    hp_best = min(hp_scores, key=lambda item: (item[2], item[1], item[0]))
    mana_best = min(mana_scores, key=lambda item: (item[2], item[1], item[0]))
    expected = (candidate.body_x, candidate.body_y)
    return (
        (hp_best[0], hp_best[1]) == expected
        and (mana_best[0], mana_best[1]) == expected
    )


_CANDIDATE_OVERLAP_COVERAGE = 0.97


def _candidate_sort_key(candidate: BodySearchCandidate) -> tuple[float, int, int, int]:
    return (
        candidate.mean_error,
        candidate.max_error,
        candidate.hud_y,
        candidate.hud_x,
    )


def _candidate_body_overlap_coverage(
    first: BodySearchCandidate,
    second: BodySearchCandidate,
    renderer: object,
) -> float:
    """Return the fraction of the two resource bodies shared by both windows.

    Compare the HP and Mana strips as two separate rectangles. The empty gap
    between them is not part of the evidence, and a one-pixel vertical offset
    must not be mistaken for the same HUD position.
    """
    overlap_x = max(0, renderer.body_width - abs(first.body_x - second.body_x))
    overlap_y = max(0, renderer.body_height - abs(first.body_y - second.body_y))
    shared_pixels = 2 * overlap_x * overlap_y
    total_pixels = 2 * renderer.body_width * renderer.body_height
    return shared_pixels / total_pixels


def _group_overlapping_candidates(
    candidates: list[BodySearchCandidate],
    renderer: object,
) -> list[BodySearchCandidate]:
    """Keep the best-scoring representative of each nearly identical window.

    Candidates are processed from best to worst, so each group's first member
    is its representative. A candidate joins a group only when at least 97%
    of the HP and Mana body pixels overlap the representative. This collapses
    adjacent scan offsets of the same bars without merging distinct HUDs.
    """
    representatives: list[BodySearchCandidate] = []
    for candidate in sorted(candidates, key=_candidate_sort_key):
        if any(
            _candidate_body_overlap_coverage(candidate, representative, renderer)
            >= _CANDIDATE_OVERLAP_COVERAGE
            for representative in representatives
        ):
            continue
        representatives.append(candidate)
    return representatives


def search_hud_bodies(
    rgb: NDArray,
    config: HUDSearchConfig = HUDSearchConfig(),
) -> BodySearchResult:
    """Find one aligned HP/ES + Mana body pair; ignore every frame pixel."""
    if rgb is None:
        return BodySearchResult(False, message="\u041f\u0443\u0441\u0442\u043e\u0435 \u0438\u0437\u043e\u0431\u0440\u0430\u0436\u0435\u043d\u0438\u0435")
    source = np.asarray(rgb)
    if source.ndim != 3 or source.shape[2] < 3 or source.size == 0:
        return BodySearchResult(False, message="\u041d\u0435\u0432\u0435\u0440\u043d\u044b\u0439 \u0444\u043e\u0440\u043c\u0430\u0442 \u0438\u0437\u043e\u0431\u0440\u0430\u0436\u0435\u043d\u0438\u044f")

    image = source[:, :, :3].astype(np.int16, copy=False)
    renderer = config.renderer
    height_px, width_px = image.shape[:2]
    width, height = renderer.body_width, renderer.body_height

    min_x = renderer.body_x - renderer.side_left_x
    max_x = width_px - (renderer.side_right_x - renderer.body_x + 2)
    min_y = renderer.body_y - renderer.top_y
    max_y = height_px - (renderer.mana_y_offset + height)
    if max_x < min_x or max_y < min_y:
        return BodySearchResult(False, message="\u041e\u0431\u043b\u0430\u0441\u0442\u044c \u043c\u0435\u043d\u044c\u0448\u0435 \u043f\u0430\u0440\u044b \u0442\u0435\u043b \u043f\u043e\u043b\u043e\u0441")

    search_rows = max_y - min_y + 1
    hp_cost = np.zeros((search_rows, width_px), dtype=np.int32)
    mana_cost = np.zeros_like(hp_cost)
    hp_palette = np.asarray(
        (
            renderer.es_over_hp_rows,
            renderer.hp_rows,
            renderer.es_over_empty_rows,
            renderer.empty_rows,
        ),
        dtype=np.int16,
    )
    mana_palette = np.asarray(
        (renderer.mana_rows, renderer.mana_empty_rows),
        dtype=np.int16,
    )
    for row in range(height):
        hp_map = _min_palette_cost_map(image, hp_palette[:, row, :])
        start = min_y + row
        hp_cost += hp_map[start:start + search_rows, :]

        mana_map = _min_palette_cost_map(image, mana_palette[:, row, :])
        start = min_y + renderer.mana_y_offset + row
        mana_cost += mana_map[start:start + search_rows, :]

    prefix = np.pad(
        np.cumsum(hp_cost + mana_cost, axis=1, dtype=np.int64),
        ((0, 0), (1, 0)),
    )
    window_cost = prefix[:, width:] - prefix[:, :-width]
    error_limit = config.max_mean_absolute_error * (2 * height * width * 3)
    possible = np.argwhere(window_cost[:, min_x:max_x + 1] <= error_limit)
    if possible.size == 0:
        return BodySearchResult(
            detected=False,
            message="HUD \u043d\u0435 \u043e\u0431\u043d\u0430\u0440\u0443\u0436\u0435\u043d: \u043f\u0430\u0440\u0430 \u0442\u0435\u043b HP/ES + Mana \u043d\u0435 \u043d\u0430\u0439\u0434\u0435\u043d\u0430",
        )

    # The coarse score is a lower bound on final mean_error. Nearby scan
    # offsets often describe the same physical pair of bars, so early-stop
    # decisions are based on distinct spatial groups rather than raw windows.
    possible_costs = window_cost[possible[:, 0], min_x + possible[:, 1]]
    order = np.argsort(possible_costs, kind="stable")
    candidate_xs = (min_x + possible[order, 1]).astype(np.intp, copy=False)
    candidate_ys = (min_y + possible[order, 0]).astype(np.intp, copy=False)
    lower_bounds = possible_costs[order].astype(np.float64) / (
        2 * height * width * 3
    )

    candidates: list[BodySearchCandidate] = []
    aligned: list[BodySearchCandidate] = []
    component_cache: dict[tuple[int, int], tuple[float | None, float | None]] = {}
    batch_size = 8

    for start in range(0, len(order), batch_size):
        end = min(start + batch_size, len(order))
        new_candidates = _validate_body_pairs_batch(
            image, candidate_xs[start:end], candidate_ys[start:end], config
        )
        if new_candidates:
            candidates.extend(new_candidates)
            for candidate in new_candidates:
                if _has_independent_body_alignment(
                    image, candidate, config, component_cache
                ):
                    aligned.append(candidate)

        if not candidates or not aligned:
            continue

        candidate_groups = _group_overlapping_candidates(candidates, renderer)
        aligned_groups = _group_overlapping_candidates(aligned, renderer)
        if not candidate_groups or not aligned_groups:
            continue

        next_lower_bound = (
            float("inf") if end == len(order) else float(lower_bounds[end])
        )
        if len(candidate_groups) >= 2:
            # Keep the exact best-versus-second-group score margin.
            safe_cutoff = max(
                candidate_groups[1].mean_error,
                aligned_groups[0].mean_error,
            )
        else:
            # No distinct rival has appeared. Any remaining window whose
            # lower bound is above best + ambiguity_margin cannot change the
            # acceptance decision, so we can stop without scanning the tail.
            safe_cutoff = max(
                candidate_groups[0].mean_error + config.ambiguity_margin,
                aligned_groups[0].mean_error,
            )
        if next_lower_bound > safe_cutoff:
            break

    if not candidates:
        return BodySearchResult(
            detected=False,
            message="\u041f\u0430\u0440\u0430 \u0442\u0435\u043b HP/ES + Mana \u043d\u0435 \u043f\u0440\u043e\u0448\u043b\u0430 \u043f\u0440\u043e\u0432\u0435\u0440\u043a\u0443",
        )

    candidate_groups = _group_overlapping_candidates(candidates, renderer)
    aligned_groups = _group_overlapping_candidates(aligned, renderer)
    positions = tuple((item.hud_x, item.hud_y) for item in candidate_groups[:32])
    scores = tuple(
        (item.hud_x, item.hud_y, round(item.mean_error, 6), item.max_error)
        for item in candidate_groups[:32]
    )
    margin = (
        None
        if len(candidate_groups) == 1
        else candidate_groups[1].mean_error - candidate_groups[0].mean_error
    )

    if not aligned_groups:
        return BodySearchResult(
            detected=False,
            candidate_count=len(candidate_groups),
            candidate_positions=positions,
            candidate_scores=scores,
            score_margin=margin,
            message="HP/ES \u0438 Mana \u043f\u0440\u0435\u0434\u043f\u043e\u0447\u0438\u0442\u0430\u044e\u0442 \u0440\u0430\u0437\u043d\u044b\u0435 \u043a\u043e\u043e\u0440\u0434\u0438\u043d\u0430\u0442\u044b \u2014 \u043a\u0430\u0434\u0440 \u043e\u0442\u043a\u043b\u043e\u043d\u0451\u043d",
        )

    if margin is not None and margin < config.ambiguity_margin:
        return BodySearchResult(
            detected=False,
            candidate_count=len(candidate_groups),
            candidate_positions=positions,
            candidate_scores=scores,
            score_margin=margin,
            message=f"\u041d\u0435\u043e\u0434\u043d\u043e\u0437\u043d\u0430\u0447\u043d\u044b\u0439 \u043f\u043e\u0438\u0441\u043a: \u0440\u0430\u0437\u043d\u0438\u0446\u0430 \u043e\u0446\u0435\u043d\u043e\u043a {margin:.3f}",
        )

    return BodySearchResult(
        detected=True,
        candidate_count=len(candidate_groups),
        candidate_positions=positions,
        candidate_scores=scores,
        candidate=aligned_groups[0],
        score_margin=margin,
        message="????????? HUD ???????????? ???????????? ?????? HP/ES ? Mana",
    )


class BodyOnlyHUDDetector:
    """Small adapter around the calibrated joint-body search."""

    def __init__(self, config: HUDSearchConfig | None = None) -> None:
        self.config = config or HUDSearchConfig()

    def detect(self, rgb: NDArray) -> BodySearchResult:
        return search_hud_bodies(rgb, self.config)
