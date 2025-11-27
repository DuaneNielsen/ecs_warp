"""
Low-overhead profiling timer for performance measurement.
"""

import time


class Timer:
    """Low-overhead timer using time.perf_counter_ns()."""

    def __init__(self):
        self.samples = {}  # name -> list of durations (ns)
        self._start_times = {}  # name -> start time (ns)

    def start(self, name: str):
        """Start timing a named section."""
        self._start_times[name] = time.perf_counter_ns()

    def stop(self, name: str):
        """Stop timing a named section and record the duration."""
        end = time.perf_counter_ns()
        duration = end - self._start_times[name]
        if name not in self.samples:
            self.samples[name] = []
        self.samples[name].append(duration)

    def report(self, clear=True):
        """Print average times in milliseconds."""
        for name, samples in self.samples.items():
            avg_ns = sum(samples) / len(samples)
            avg_ms = avg_ns / 1_000_000
            print(f"  {name}: {avg_ms:.3f}ms ({len(samples)} samples)")
        if clear:
            self.samples.clear()


# Global timer instance for convenience
timer = Timer()
