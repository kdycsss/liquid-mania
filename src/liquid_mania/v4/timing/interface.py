"""Data contracts and pure-float64 multi-redline BeatGrid for Liquid-Mania v4.

Zero PyTorch, torchaudio, ncps, beat_this, or v4.dataset dependencies.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import math
from typing import Literal, overload

import numpy as np

MAX_VALID_REDLINE_BPM: float = 2000.0
MIN_VALID_BEAT_LENGTH_MS: float = 60000.0 / MAX_VALID_REDLINE_BPM  # 30.0 ms


@dataclass(frozen=True)
class RedLine:
    """Single uninherited .osu redline (downbeat/measure anchor)."""

    time_ms: float
    bpm: float
    meter: int = 4

    def __post_init__(self) -> None:
        if isinstance(self.meter, bool) or not isinstance(self.meter, (int, np.integer)):
            raise ValueError(f"Invalid RedLine meter={self.meter!r}")
        t_val = float(self.time_ms)
        bpm_val = float(self.bpm)
        m_val = int(self.meter)
        if not (math.isfinite(t_val) and math.isfinite(bpm_val) and bpm_val > 0.0):
            raise ValueError(f"Invalid RedLine(time_ms={self.time_ms}, bpm={self.bpm})")
        if m_val < 1:
            raise ValueError(f"Invalid RedLine meter={self.meter}")
        object.__setattr__(self, "time_ms", t_val)
        object.__setattr__(self, "bpm", bpm_val)
        object.__setattr__(self, "meter", m_val)

    @property
    def beat_length_ms(self) -> float:
        """Duration of one beat in milliseconds."""
        return 60000.0 / self.bpm


@dataclass(frozen=True)
class TimingCandidate:
    """Single ranked tempo + downbeat-anchored measure offset candidate."""

    bpm: float
    offset_ms: float
    score: float


@dataclass(frozen=True)
class TimingResult:
    """Output of ArrowVortexTimingEngine.analyze()."""

    red_lines: tuple[RedLine, ...]
    primary_bpm: float
    primary_offset_ms: float
    confidence: float
    is_variable_bpm: bool
    backend: Literal["arrowvortex", "user_override", "degenerate_fallback"]
    candidates: tuple[TimingCandidate, ...]

    def __post_init__(self) -> None:
        if len(self.red_lines) < 1:
            raise ValueError("TimingResult requires >= 1 RedLine")
        for i in range(1, len(self.red_lines)):
            if not (self.red_lines[i].time_ms > self.red_lines[i - 1].time_ms):
                raise ValueError("TimingResult.red_lines must have strictly increasing time_ms")
        if (
            self.primary_bpm != self.red_lines[0].bpm
            or self.primary_offset_ms != self.red_lines[0].time_ms
        ):
            raise ValueError(
                "TimingResult primary_bpm/primary_offset_ms must match red_lines[0]"
            )

    def to_beat_grid(self) -> BeatGrid:
        """Convert this timing result into an immutable BeatGrid."""
        return BeatGrid.from_red_lines(self.red_lines)


def _extract_tp_field(row: Mapping[str, object] | object, key: str, default: object = None) -> object:
    if isinstance(row, Mapping):
        return row.get(key, default)
    return getattr(row, key, default)


class BeatGrid:
    """Immutable, pure-float64 continuous beat-time coordinate mapper.

    Strictly a pure function of ``red_lines`` (zero hidden override state).
    Supports both scalar floats and vectorized 1D float64 NumPy arrays.
    """

    __slots__ = (
        "_red_lines",
        "_t",
        "_bl",
        "_m",
        "_m_f",
        "_B",
        "_s0",
        "_t_bar0",
        "_bar_origins",
    )

    def __init__(self, red_lines: Sequence[RedLine]) -> None:
        rl_tuple = tuple(red_lines)
        if not rl_tuple:
            raise ValueError("BeatGrid requires >= 1 RedLine")
        for idx, rl in enumerate(rl_tuple):
            if not isinstance(rl, RedLine):
                raise ValueError(f"Expected RedLine at index {idx}, got {type(rl).__name__}")
            if idx > 0 and not (rl.time_ms > rl_tuple[idx - 1].time_ms):
                raise ValueError("BeatGrid red_lines must have strictly increasing time_ms")
        self._red_lines: tuple[RedLine, ...] = rl_tuple
        n = len(rl_tuple)

        t = np.array([rl.time_ms for rl in rl_tuple], dtype=np.float64)
        bl = np.array([rl.beat_length_ms for rl in rl_tuple], dtype=np.float64)
        m = np.array([rl.meter for rl in rl_tuple], dtype=np.int32)
        m_f = m.astype(np.float64)
        if not (np.all(np.isfinite(bl)) and np.all(bl > 0.0) and np.all(np.isfinite(m_f * bl))):
            raise ValueError("BeatGrid red_lines produce non-finite beat_length_ms or bar_len")

        cum_b = np.zeros(n, dtype=np.float64)
        if n > 1:
            cum_b[1:] = np.cumsum((t[1:] - t[:-1]) / bl[:-1])
            if not np.all(np.isfinite(cum_b)):
                raise ValueError("BeatGrid cumulative beats overflowed float64")

        # First segment overlapping [0, +inf): smallest i with t_{i+1} > 0.0 (t_R = +inf).
        s0 = 0
        while s0 < n - 1 and t[s0 + 1] <= 0.0:
            s0 += 1

        bar_len = float(m_f[s0] * bl[s0])
        if not (math.isfinite(bar_len) and bar_len > 0.0):
            raise ValueError(f"Invalid non-finite bar_len={bar_len}")
        k_shift = math.floor(-float(t[s0]) / bar_len + 1e-9)
        if s0 < n - 1 and k_shift > 0:
            max_shift = max(0, math.floor((float(t[s0 + 1]) - float(t[s0])) / bar_len - 1e-9))
            k_shift = min(k_shift, max_shift)
        t_bar0 = float(t[s0]) + float(k_shift) * bar_len
        # Snap positive ULP dust introduced by the +1e-9 floor guard back to exact 0.0
        # so t_bar0 <= 0.0 < t_bar0 + bar_len holds strictly without prepending a phantom bar.
        if t_bar0 > 0.0:
            t_bar0 = 0.0

        bar_origins = np.zeros(n, dtype=np.int64)
        if s0 + 1 < n:
            bar_origins[s0 + 1] = max(
                1,
                math.ceil((float(t[s0 + 1]) - t_bar0) / bar_len - 0.02 / float(m_f[s0])),
            )
        for i in range(s0 + 2, n):
            span_bars = (float(cum_b[i]) - float(cum_b[i - 1])) / float(m_f[i - 1])
            bar_origins[i] = bar_origins[i - 1] + max(
                1,
                math.ceil(span_bars - 0.02 / float(m_f[i - 1])),
            )

        self._t = t
        self._bl = bl
        self._m = m
        self._m_f = m_f
        self._B = cum_b
        self._s0 = s0
        self._t_bar0 = t_bar0
        self._bar_origins = bar_origins

    @property
    def red_lines(self) -> tuple[RedLine, ...]:
        """Sorted, deduplicated uninherited red lines."""
        return self._red_lines

    @classmethod
    def from_red_lines(cls, red_lines: Sequence[RedLine]) -> BeatGrid:
        """Stable-sort by time_ms and deduplicate identical time_ms (last-wins)."""
        if not red_lines:
            raise ValueError("BeatGrid.from_red_lines requires >= 1 RedLine")
        ordered = sorted(red_lines, key=lambda rl: rl.time_ms)
        deduped: list[RedLine] = []
        for rl in ordered:
            if deduped and rl.time_ms == deduped[-1].time_ms:
                deduped[-1] = rl
            else:
                deduped.append(rl)
        return cls(tuple(deduped))

    @classmethod
    def from_timing_points(cls, rows: Sequence[Mapping[str, object] | object]) -> BeatGrid:
        """Construct a BeatGrid from mapping rows or LosslessTimingPoint dataclasses.

        Filters to ``uninherited == True``, finite ``time_ms``, finite
        ``beat_length_ms >= 30.0`` (``0.0 < 60000.0 / bl <= 2000.0 BPM``), clamps
        ``meter <= 0`` to ``4`` before constructing ``RedLine``, sorts stably by
        ``(time_ms, tp_order)`` when ``tp_order`` is present, and deduplicates
        identical ``time_ms`` (last-wins).
        """
        candidates: list[tuple[float, int, int, RedLine]] = []
        for idx, row in enumerate(rows):
            if not bool(_extract_tp_field(row, "uninherited", False)):
                continue
            raw_t = _extract_tp_field(row, "time_ms", None)
            raw_bl = _extract_tp_field(row, "beat_length_ms", None)
            if raw_t is None or raw_bl is None:
                continue
            try:
                t_ms = float(raw_t)
                bl_ms = float(raw_bl)
            except (TypeError, ValueError):
                continue
            if not (math.isfinite(t_ms) and math.isfinite(bl_ms) and bl_ms >= MIN_VALID_BEAT_LENGTH_MS):
                continue
            bpm = 60000.0 / bl_ms
            if not (math.isfinite(bpm) and 0.0 < bpm <= MAX_VALID_REDLINE_BPM):
                continue

            raw_meter = _extract_tp_field(row, "meter", 4)
            try:
                meter_val = int(raw_meter) if raw_meter is not None else 4
            except (TypeError, ValueError):
                meter_val = 4
            if meter_val <= 0:
                meter_val = 4
            if not math.isfinite(float(meter_val) * bl_ms):
                continue

            raw_order = _extract_tp_field(row, "tp_order", None)
            tp_order = int(raw_order) if raw_order is not None else idx
            candidates.append((t_ms, tp_order, idx, RedLine(time_ms=t_ms, bpm=bpm, meter=meter_val)))

        if not candidates:
            raise ValueError("No valid uninherited redlines found in timing_points")

        candidates.sort(key=lambda item: (item[0], item[1], item[2]))
        deduped: list[RedLine] = []
        for _, _, _, rl in candidates:
            if deduped and rl.time_ms == deduped[-1].time_ms:
                deduped[-1] = rl
            else:
                deduped.append(rl)
        return cls(tuple(deduped))

    @overload
    def ms_to_beat(self, t_ms: float) -> float: ...
    @overload
    def ms_to_beat(self, t_ms: np.ndarray) -> np.ndarray: ...

    def ms_to_beat(self, t_ms: float | np.ndarray) -> float | np.ndarray:
        """Map continuous millisecond timestamp(s) to continuous beat index."""
        if np.ndim(t_ms) == 0:
            t = float(t_ms)
            idx = int(np.searchsorted(self._t, t, side="right")) - 1
            if idx < 0:
                idx = 0
            return float(self._B[idx] + (t - self._t[idx]) / self._bl[idx])

        arr = np.asarray(t_ms, dtype=np.float64)
        if arr.size == 0:
            return np.empty(0, dtype=np.float64)
        idx = np.searchsorted(self._t, arr, side="right") - 1
        np.maximum(idx, 0, out=idx)
        return self._B[idx] + (arr - self._t[idx]) / self._bl[idx]

    @overload
    def beat_to_ms(self, beat: float) -> float: ...
    @overload
    def beat_to_ms(self, beat: np.ndarray) -> np.ndarray: ...

    def beat_to_ms(self, beat: float | np.ndarray) -> float | np.ndarray:
        """Inverse bijection mapping continuous beat index to milliseconds."""
        if np.ndim(beat) == 0:
            b = float(beat)
            idx = int(np.searchsorted(self._B, b, side="right")) - 1
            if idx < 0:
                idx = 0
            return float(self._t[idx] + (b - self._B[idx]) * self._bl[idx])

        arr = np.asarray(beat, dtype=np.float64)
        if arr.size == 0:
            return np.empty(0, dtype=np.float64)
        idx = np.searchsorted(self._B, arr, side="right") - 1
        np.maximum(idx, 0, out=idx)
        return self._t[idx] + (arr - self._B[idx]) * self._bl[idx]

    @overload
    def meter_at(self, t_ms: float) -> int: ...
    @overload
    def meter_at(self, t_ms: np.ndarray) -> np.ndarray: ...

    def meter_at(self, t_ms: float | np.ndarray) -> int | np.ndarray:
        """Return active segment time-signature numerator (m_0 for t < t_0)."""
        if np.ndim(t_ms) == 0:
            t = float(t_ms)
            idx = int(np.searchsorted(self._t, t, side="right")) - 1
            if idx < 0:
                idx = 0
            return int(self._m[idx])

        arr = np.asarray(t_ms, dtype=np.float64)
        if arr.size == 0:
            return np.empty(0, dtype=np.int32)
        idx = np.searchsorted(self._t, arr, side="right") - 1
        np.maximum(idx, 0, out=idx)
        return self._m[idx]

    @overload
    def bar_index(self, t_ms: float) -> int: ...
    @overload
    def bar_index(self, t_ms: np.ndarray) -> np.ndarray: ...

    def bar_index(self, t_ms: float | np.ndarray) -> int | np.ndarray:
        """Return non-negative bar index covering [0, +inf) (0 for t < t_bar0)."""
        n = self._t.size
        if np.ndim(t_ms) == 0:
            t = float(t_ms)
            if t < self._t_bar0:
                return 0
            seg = int(np.searchsorted(self._t, t, side="right")) - 1
            if seg < self._s0:
                seg = self._s0
            anchor = self._t_bar0 if seg == self._s0 else float(self._t[seg])
            db_eff = (t - anchor) / float(self._bl[seg])
            raw_bar = int(self._bar_origins[seg]) + math.floor(db_eff / float(self._m_f[seg]))
            if seg < n - 1:
                max_bar = int(self._bar_origins[seg + 1]) - 1
                if raw_bar > max_bar:
                    return max_bar
            return int(raw_bar)

        arr = np.asarray(t_ms, dtype=np.float64)
        if arr.size == 0:
            return np.empty(0, dtype=np.int32)

        pre = arr < self._t_bar0
        seg = np.searchsorted(self._t, arr, side="right") - 1
        np.maximum(seg, self._s0, out=seg)

        anchors = np.where(seg == self._s0, self._t_bar0, self._t[seg])
        db_eff = (arr - anchors) / self._bl[seg]
        raw_bar = self._bar_origins[seg] + np.floor(db_eff / self._m_f[seg]).astype(np.int64)

        if n > 1:
            has_next = seg < (n - 1)
            next_bar = self._bar_origins[np.minimum(seg + 1, n - 1)]
            overhang = (~pre) & has_next & (raw_bar > (next_bar - 1))
            bars = np.where(overhang, next_bar - 1, raw_bar)
        else:
            bars = raw_bar

        return np.where(pre, 0, bars).astype(np.int32)

    @overload
    def beat_in_bar(self, t_ms: float) -> float: ...
    @overload
    def beat_in_bar(self, t_ms: np.ndarray) -> np.ndarray: ...

    def beat_in_bar(self, t_ms: float | np.ndarray) -> float | np.ndarray:
        """Return fractional beat within bar strictly in [0.0, meter) everywhere."""
        n = self._t.size
        if np.ndim(t_ms) == 0:
            t = float(t_ms)
            if t < self._t_bar0:
                idx = int(np.searchsorted(self._t, t, side="right")) - 1
                if idx < 0:
                    idx = 0
                m_f = float(self._m_f[idx])
                rem = ((t - float(self._t[idx])) / float(self._bl[idx])) % m_f
                return 0.0 if rem >= m_f else float(rem)

            seg = int(np.searchsorted(self._t, t, side="right")) - 1
            if seg < self._s0:
                seg = self._s0
            anchor = self._t_bar0 if seg == self._s0 else float(self._t[seg])
            db_eff = (t - anchor) / float(self._bl[seg])
            m_f = float(self._m_f[seg])
            raw_bar = int(self._bar_origins[seg]) + math.floor(db_eff / m_f)
            if seg < n - 1 and raw_bar > int(self._bar_origins[seg + 1]) - 1:
                return float(np.nextafter(m_f, 0.0))
            rem = db_eff % m_f
            return 0.0 if rem >= m_f else float(rem)

        arr = np.asarray(t_ms, dtype=np.float64)
        if arr.size == 0:
            return np.empty(0, dtype=np.float64)

        pre = arr < self._t_bar0
        seg = np.searchsorted(self._t, arr, side="right") - 1
        np.maximum(seg, self._s0, out=seg)

        anchors = np.where(seg == self._s0, self._t_bar0, self._t[seg])
        db_eff = (arr - anchors) / self._bl[seg]
        m_f = self._m_f[seg]
        rem = np.mod(db_eff, m_f)
        bib = np.where(rem >= m_f, 0.0, rem)

        if n > 1:
            raw_bar = self._bar_origins[seg] + np.floor(db_eff / m_f).astype(np.int64)
            has_next = seg < (n - 1)
            next_bar = self._bar_origins[np.minimum(seg + 1, n - 1)]
            overhang = (~pre) & has_next & (raw_bar > (next_bar - 1))
            if np.any(overhang):
                bib = np.where(overhang, np.nextafter(m_f, 0.0), bib)

        if np.any(pre):
            t_pre = arr[pre]
            idx_pre = np.searchsorted(self._t, t_pre, side="right") - 1
            np.maximum(idx_pre, 0, out=idx_pre)
            m_pre = self._m_f[idx_pre]
            rem_pre = np.mod((t_pre - self._t[idx_pre]) / self._bl[idx_pre], m_pre)
            bib[pre] = np.where(rem_pre >= m_pre, 0.0, rem_pre)

        return bib

    def num_bars(self, duration_ms: float) -> int:
        """Return total number of bars covering [0, duration_ms)."""
        dur = float(duration_ms)
        if not math.isfinite(dur):
            raise ValueError(f"duration_ms must be finite, got {duration_ms}")
        if dur <= 0.0:
            return 0
        return int(self.bar_index(dur - 1e-6)) + 1

    def bar_bounds_ms(self, bar_idx: int) -> tuple[float, float]:
        """Return gap-free, overlap-free (t_start_ms, t_end_ms) for bar_idx >= 0."""
        if isinstance(bar_idx, bool) or not isinstance(bar_idx, (int, np.integer)):
            raise ValueError(f"bar_idx must be an integer >= 0, got {bar_idx!r}")
        b_idx = int(bar_idx)
        if b_idx < 0:
            raise ValueError(f"bar_idx must be >= 0, got {bar_idx}")

        n = self._t.size
        rel = int(np.searchsorted(self._bar_origins[self._s0 :], b_idx, side="right")) - 1
        if rel < 0:
            rel = 0
        seg = self._s0 + rel

        anchor = self._t_bar0 if seg == self._s0 else float(self._t[seg])
        bar_len = float(self._m_f[seg] * self._bl[seg])
        t_start = anchor + float(b_idx - int(self._bar_origins[seg])) * bar_len
        if seg < n - 1 and b_idx == int(self._bar_origins[seg + 1]) - 1:
            t_end = float(self._t[seg + 1])
        else:
            t_end = t_start + bar_len
        return (t_start, t_end)

    def scale_tempo(self, rate: float) -> BeatGrid:
        """Return a new BeatGrid with time_ms /= rate and bpm *= rate."""
        r = float(rate)
        if not (math.isfinite(r) and r > 0.0):
            raise ValueError(f"rate must be finite and > 0, got {rate}")
        return BeatGrid.from_red_lines(
            [RedLine(time_ms=rl.time_ms / r, bpm=rl.bpm * r, meter=rl.meter) for rl in self._red_lines]
        )

    def shift_offset(self, delta_ms: float) -> BeatGrid:
        """Return a new pure BeatGrid with time_ms += delta_ms."""
        d = float(delta_ms)
        if not math.isfinite(d):
            raise ValueError(f"delta_ms must be finite, got {delta_ms}")
        return BeatGrid.from_red_lines(
            [RedLine(time_ms=rl.time_ms + d, bpm=rl.bpm, meter=rl.meter) for rl in self._red_lines]
        )

    def scale_octave(self, factor: float) -> BeatGrid:
        """Return a new BeatGrid with bpm *= factor."""
        f = float(factor)
        if not (math.isfinite(f) and f > 0.0):
            raise ValueError(f"factor must be finite and > 0, got {factor}")
        return BeatGrid.from_red_lines(
            [RedLine(time_ms=rl.time_ms, bpm=rl.bpm * f, meter=rl.meter) for rl in self._red_lines]
        )

    def base_beat_grid_hash(self) -> str:
        """Deterministic 16-hex SHA-256 over canonical rounded redline tuples."""
        lines = [
            f"{round(rl.time_ms, 3) + 0.0:.3f},{round(rl.bpm, 4) + 0.0:.4f},{rl.meter}"
            for rl in self._red_lines
        ]
        payload = "\n".join(lines).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]
