"""Accumulate phase times without changing the order of method computations."""

from time import perf_counter


class PhaseTimer:
    def __init__(self):
        self.times = {"calibration": 0.0, "test": 0.0}
        self.phase = "calibration"
        self.started = perf_counter()

    def switch(self, phase):
        now = perf_counter()
        self.times[self.phase] += now - self.started
        self.phase = phase
        self.started = now

    def finish(self, result):
        self.switch(self.phase)
        result.update(
            calibration_time=self.times["calibration"],
            test_time=self.times["test"],
            total_time=self.times["calibration"] + self.times["test"],
        )
        return result
