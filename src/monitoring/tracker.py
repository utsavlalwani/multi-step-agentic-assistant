import json, time, logging, os
import math
import threading
from collections import deque
from datetime import datetime
from typing import Dict
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()

LOG_DIR = os.getenv("LOG_DIR", "./logs")
Path(LOG_DIR).mkdir(exist_ok=True)

logger = logging.getLogger("langgraph_agent")
logger.setLevel(logging.INFO)
if not logger.handlers:
    _file_handler = logging.FileHandler(f"{LOG_DIR}/agent_{datetime.now().strftime('%Y%m%d')}.log")
    _console_handler = logging.StreamHandler()
    _fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s — %(message)s")
    _file_handler.setFormatter(_fmt)
    _console_handler.setFormatter(_fmt)
    logger.addHandler(_file_handler)
    logger.addHandler(_console_handler)
    logger.propagate = False


class _LatencyStats:
    """Rolling-window latency aggregator. Bounded deque + nearest-rank percentiles.
    Lock-guarded because the graph runs in a threadpool, so requests land on
    different threads."""

    def __init__(self, window: int = 1000):
        self._latencies = deque(maxlen=window)
        self._lock = threading.Lock()

    def record(self, latency_ms: float) -> None:
        with self._lock:
            self._latencies.append(latency_ms)

    def snapshot(self) -> dict:
        with self._lock:
            data = sorted(self._latencies)
        n = len(data)
        if n == 0:
            return {"count": 0, "p50_ms": None, "p95_ms": None, "p99_ms": None}

        def _pct(p: float) -> float:
            rank = max(1, math.ceil(p / 100 * n))  # nearest-rank
            return data[rank - 1]

        return {"count": n, "p50_ms": _pct(50), "p95_ms": _pct(95), "p99_ms": _pct(99)}


latency_stats = _LatencyStats()


class RequestMonitor:
    """
    Tracks the per-request cost, latency, and node timings.
    Logs structured JSON per request.
    """

    def __init__(self):
        self.start_time = time.time()

    def log_request(self, question: str, state: Dict, request_id: str = "", status: str = "success"):
        """
        Logs a completed request with all the metrics.
        """
        latency_ms = round((time.time() - self.start_time) * 1000, 2)
        latency_stats.record(latency_ms)

        log_entry = {
            "request_id": request_id,
            "timestamp": datetime.utcnow().isoformat(),
            "status": status,
            "latency_ms": latency_ms,
            "p95_latency_ms": latency_stats.snapshot()["p95_ms"],
            "question_length": len(question),
            "input_tokens": state.get("total_input_tokens", 0),
            "output_tokens": state.get("total_output_tokens", 0),
            "cost_usd": state.get("total_cost_usd", 0.0),
            "reflections": state.get("reflection_count", 0),
            "node_timings": state.get("node_timings", {}),
        }

        logger.info(json.dumps(log_entry))

        return log_entry
