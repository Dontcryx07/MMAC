import statistics
from collections import deque
from dataclasses import fields


class RollingBuffer:
    """Sliding window of BlockOutput entries, evicting entries older than window_seconds."""

    def __init__(self, window_seconds: float):
        self.window_seconds = window_seconds
        self._entries: deque[tuple[float, object]] = deque()

    def add(self, timestamp_s: float, output: object) -> None:
        self._entries.append((timestamp_s, output))
        cutoff = timestamp_s - self.window_seconds
        while self._entries and self._entries[0][0] < cutoff:
            self._entries.popleft()

    def __len__(self) -> int:
        return len(self._entries)

    def summarize(self) -> dict:
        """
        Returns min / max / mean per numeric field across the current window.
        Non-numeric fields (str, dict, etc.) are skipped.
        """
        if not self._entries:
            return {}

        summaries: dict[str, dict] = {}
        for _, entry in self._entries:
            if hasattr(entry, "__dataclass_fields__"):
                for f in fields(entry):
                    val = getattr(entry, f.name)
                    if isinstance(val, (int, float)):
                        if f.name not in summaries:
                            summaries[f.name] = {"values": []}
                        summaries[f.name]["values"].append(val)

        result = {}
        for name, data in summaries.items():
            vals = data["values"]
            if vals:
                result[name] = {
                    "min": min(vals),
                    "max": max(vals),
                    "mean": statistics.mean(vals),
                    "count": len(vals),
                }
        return result


class HistoryStore:
    """Owns a fast + slow RollingBuffer pair per block name."""

    def __init__(self, fast_seconds: float = 10.0, slow_seconds: float = 240.0):
        self.fast_seconds = fast_seconds
        self.slow_seconds = slow_seconds
        block_names = ("rppg_block", "mer_block", "macro_action_block")
        self.fast = {name: RollingBuffer(fast_seconds) for name in block_names}
        self.slow = {name: RollingBuffer(slow_seconds) for name in block_names}
