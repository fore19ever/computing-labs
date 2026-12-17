"""Fourth-order Runge-Kutta integration for vector states."""
import numpy as np


def integrate(rhs, initial, times):
    t = np.asarray(times, dtype=float)
    if t.ndim != 1 or not t.size or not np.isfinite(t).all() or (np.diff(t) <= 0).any():
        raise ValueError("Expected increasing finite sample times")
    states = np.empty((len(t), len(initial)))
    states[0] = initial
    for i, dt in enumerate(np.diff(t)):
        x, y = t[i], states[i]
        k1 = rhs(x, y)
        k2 = rhs(x + dt / 2, y + dt * k1 / 2)
        k3 = rhs(x + dt / 2, y + dt * k2 / 2)
        k4 = rhs(x + dt, y + dt * k3)
        states[i+1] = y + dt * (k1 + 2*k2 + 2*k3 + k4) / 6
    return states


if __name__ == "__main__":
    for n in (5, 10, 20, 40):
        xs = integrate(lambda t, y: -y, [1], np.linspace(0, 1, n+1))
        print(n, abs(xs[-1, 0] - np.exp(-1)))
