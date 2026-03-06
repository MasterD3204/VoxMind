# src/core/latency.py
# ═══════════════════════════════════════════════════════════════
# 📚 perf_counter: chính xác hơn time.time() cho benchmark.
# 📚 Context Manager: `with tracker.measure("stt"):` tự start/stop.
# 📚 Percentile (p50, p95, p99): production metrics chuẩn.
# ═══════════════════════════════════════════════════════════════

from __future__ import annotations

import statistics
from contextlib import contextmanager
from time import perf_counter

from src.core.models import TurnLatency


class LatencyTracker:
    """
    Đo latency từng bước trong 1 turn.

    Usage:
        tracker = LatencyTracker()
        tracker.start_turn()

        with tracker.measure("stt"):
            result = stt.transcribe(audio)

        latency = tracker.to_turn_latency()
    """

    def __init__(self):
        self._start_times: dict[str, float] = {}
        self._durations: dict[str, float] = {}
        self._turn_start: float | None = None

    def reset(self) -> None:
        self._start_times.clear()
        self._durations.clear()
        self._turn_start = None

    def start_turn(self) -> None:
        self._turn_start = perf_counter()

    def start(self, step_name: str) -> None:
        self._start_times[step_name] = perf_counter()

    def stop(self, step_name: str) -> float:
        if step_name not in self._start_times:
            return 0.0
        duration_ms = (perf_counter() - self._start_times[step_name]) * 1000
        self._durations[step_name] = duration_ms
        return duration_ms

    @contextmanager
    def measure(self, step_name: str):
        self.start(step_name)
        try:
            yield
        finally:
            self.stop(step_name)

    def get_duration(self, step_name: str) -> float:
        return self._durations.get(step_name, 0.0)

    def get_e2e(self) -> float:
        if self._turn_start is None:
            return 0.0
        return (perf_counter() - self._turn_start) * 1000

    def to_turn_latency(self) -> TurnLatency:
        return TurnLatency(
            vad_ms=self._durations.get("vad", 0.0),
            stt_ms=self._durations.get("stt", 0.0),
            rag_ms=self._durations.get("rag", 0.0),
            llm_first_token_ms=self._durations.get("llm_first_token", 0.0),
            llm_total_ms=self._durations.get("llm_total", 0.0),
            tts_first_audio_ms=self._durations.get("tts_first_audio", 0.0),
            tts_total_ms=self._durations.get("tts_total", 0.0),
            e2e_ms=self.get_e2e(),
        )

    def summary(self) -> dict[str, float]:
        return {k: round(v, 2) for k, v in self._durations.items()}


class LatencyAggregator:
    """
    Gom latency nhiều turns -> tính avg, p50, p95, p99.
    📚 p95: 95% requests nhanh hơn giá trị này. Production thường track p95/p99.
    """

    def __init__(self):
        self._history: list[TurnLatency] = []

    def add(self, latency: TurnLatency) -> None:
        self._history.append(latency)

    @property
    def count(self) -> int:
        return len(self._history)

    def get_stats(self, field_name: str) -> dict[str, float]:
        values = [getattr(lat, field_name) for lat in self._history if getattr(lat, field_name) > 0]

        if not values:
            return {"count": 0, "avg": 0, "p50": 0, "p95": 0, "p99": 0}

        values_sorted = sorted(values)
        return {
            "count": len(values),
            "avg": round(statistics.mean(values), 2),
            "min": round(values_sorted[0], 2),
            "max": round(values_sorted[-1], 2),
            "p50": round(self._percentile(values_sorted, 50), 2),
            "p95": round(self._percentile(values_sorted, 95), 2),
            "p99": round(self._percentile(values_sorted, 99), 2),
        }

    def full_report(self) -> dict[str, dict]:
        fields = ["vad_ms", "stt_ms", "rag_ms", "llm_first_token_ms",
                   "llm_total_ms", "tts_first_audio_ms", "tts_total_ms", "e2e_ms"]
        return {f: self.get_stats(f) for f in fields}

    @staticmethod
    def _percentile(sorted_values: list[float], pct: float) -> float:
        """
        📚 Tính percentile thủ công (không cần numpy).
        Index = (percentile / 100) * (N - 1), nội suy tuyến tính.
        """
        if not sorted_values:
            return 0.0
        k = (pct / 100) * (len(sorted_values) - 1)
        f = int(k)
        c = f + 1
        if c >= len(sorted_values):
            return sorted_values[-1]
        d = k - f
        return sorted_values[f] + d * (sorted_values[c] - sorted_values[f])
