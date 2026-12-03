"""Tiny in-memory monitoring: request counts, latency percentiles, fallback rate."""
from __future__ import annotations

import threading
import time
from collections import defaultdict, deque

import numpy as np


class StatsCollector:
    def __init__(self, window: int = 1000):
        self._lock = threading.Lock()
        self._latency = defaultdict(lambda: deque(maxlen=window))
        self._requests = defaultdict(int)
        self._fallbacks = defaultdict(int)
        self._errors = 0
        self.started_at = time.time()

    def record(self, model: str, latency_ms: float, fallback: bool) -> None:
        with self._lock:
            self._requests[model] += 1
            self._latency[model].append(latency_ms)
            if fallback:
                self._fallbacks[model] += 1

    def record_error(self) -> None:
        with self._lock:
            self._errors += 1

    def snapshot(self) -> dict:
        with self._lock:
            models = {}
            for name, n in self._requests.items():
                lat = np.array(self._latency[name])
                models[name] = {
                    "requests": n,
                    "fallback_rate": self._fallbacks[name] / n,
                    "latency_ms_p50": float(np.percentile(lat, 50)),
                    "latency_ms_p95": float(np.percentile(lat, 95)),
                }
            return {
                "uptime_seconds": round(time.time() - self.started_at, 1),
                "total_recommendation_requests": int(sum(self._requests.values())),
                "errors": self._errors,
                "models": models,
            }
