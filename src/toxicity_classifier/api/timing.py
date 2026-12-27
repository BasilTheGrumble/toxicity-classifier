from collections import deque
from threading import Lock

import numpy as np

from toxicity_classifier.api.schemas import ResponseTimeStats

WINDOW_SIZE = 1000


class ResponseTimes:
    def __init__(self) -> None:
        self._values: deque[float] = deque(maxlen=WINDOW_SIZE)
        self._lock = Lock()

    def record(self, elapsed_ms: float) -> None:
        with self._lock:
            self._values.append(elapsed_ms)

    def stats(self) -> ResponseTimeStats:
        # Пока NumPy считает квантили, middleware может добавлять новые замеры.
        with self._lock:
            values = tuple(self._values)

        if not values:
            return ResponseTimeStats(
                window_size=WINDOW_SIZE, count=0, mean=None, p50=None, p95=None, p99=None
            )

        p50, p95, p99 = np.percentile(values, [50, 95, 99])
        return ResponseTimeStats(
            window_size=WINDOW_SIZE,
            count=len(values),
            mean=float(np.mean(values)),
            p50=float(p50),
            p95=float(p95),
            p99=float(p99),
        )
