"""Shared timing grid and paired measurements for short motion trials."""
import math
from decimal import Decimal

from .model import number, positive


def scan_times(settings):
    start, end, step = (Decimal(str(settings[key])) for key in ('start_s', 'end_s', 'step_s'))
    for i in range(int((end - start) // step) + 1):
        yield float(start + i * step)
    if (end - start) % step:
        yield float(end)


def qualify(command_s, samples, elapsed_times, repeats, floor, tolerance, quantity, unit):
    if len(samples) < repeats or len(elapsed_times) != len(samples):
        return None
    trials = sorted((number(value), positive(elapsed)) for value, elapsed in zip(samples, elapsed_times))
    spread = trials[-1][0] - trials[0][0]
    smallest = trials[0][0]
    if smallest <= floor or math.isclose(smallest, floor, rel_tol=1e-12):
        return None
    if spread > tolerance and not math.isclose(spread, tolerance, rel_tol=1e-12):
        return None
    value, measured_s = trials[(len(trials) - 1) // 2]
    return {quantity: value, 'seconds': measured_s, 'command_s': command_s,
            'spread_' + unit: spread, 'samples_' + unit: list(samples),
            'elapsed_samples_s': list(elapsed_times)}
