"""Synthetic small-angle pendulum. Estimate damping from positive peaks."""
import numpy as np
from numerics.rk4 import integrate


def simulate(t, damping, length):
    def rhs(time, state):
        angle, speed = state
        return np.array([speed, -9.81 * angle / length - 2 * damping * speed])
    return integrate(rhs, [0.1, 0], t)[:, 0]


def estimate(t, angle):
    peaks = np.where((angle[1:-1] > angle[:-2]) &
                     (angle[1:-1] >= angle[2:]) & (angle[1:-1] > 0))[0] + 1
    if len(peaks) < 3:
        raise ValueError("Need at least three positive maxima")
    times = t[peaks]
    slope, intercept = np.polyfit(times, np.log(angle[peaks]), 1)
    residuals = np.log(angle[peaks]) - intercept - slope * times
    return -slope, np.diff(times).mean(), np.sqrt(np.mean(residuals**2))


if __name__ == "__main__":
    times = np.arange(0, 25, .01)
    angle = simulate(times, damping=.08, length=.85)
    rate, period, rms = estimate(times, angle)
    print(f"Damping {rate:.5f}/s, period {period:.4f}s, log residual RMS {rms:.3g}")
