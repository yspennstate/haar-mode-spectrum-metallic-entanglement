"""Check of the one-window proof at finite N.

For each circuit: X = sum_{0<|m|<=M} c_m B_m (the one-path entries of Pi C^m (1-Pi), Fourier weights of the arc
(0, l)), Y = Pi P (1-Pi) - X with P the spectral projection of C on the arc.  Printed: the largest mismatch between
an entry of B_m and the product of 2|m| consecutive rho's, the mean of |X|^2 - ln N / pi^2, the mean of |Y|^2 with
its bound 8M/(pi^2 N) + 2n/(pi^2 M), and the spread of V and of sqrt V - sqrt(ln N)/pi.
"""
import numpy as np


def circuit(size, rng):
    phase = np.exp(2j * np.pi * rng.random(size))
    a = np.sqrt(rng.beta(1, np.maximum(size - 1 - np.arange(size), 1e-9))) * phase
    a[-1] = phase[-1]
    layers = [np.eye(size, dtype=complex), np.eye(size, dtype=complex)]
    rho = np.sqrt(np.maximum(0.0, 1 - np.abs(a) ** 2))
    for k in range(size):
        t = layers[k % 2]
        if k == size - 1:
            t[k, k] = np.conj(a[k])
            continue
        t[k, k], t[k, k + 1], t[k + 1, k], t[k + 1, k + 1] = np.conj(a[k]), rho[k], rho[k], -a[k]
    return layers[0] @ layers[1], rho


def one(size, rng, ell=np.pi):
    u, rho = circuit(size, rng)
    n, top = size // 2, size // 10
    z, vec = np.linalg.eig(u)
    vec = vec / np.linalg.norm(vec, axis=0)
    inside = np.mod(np.angle(z), 2 * np.pi) < ell
    p = vec[:, inside] @ vec[:, inside].conj().T
    x = np.zeros((size, size), dtype=complex)
    power, worst, used = np.eye(size, dtype=complex), 0.0, set()
    for m in range(1, top + 1):
        power = u @ power
        c = (1 - np.exp(-1j * m * ell)) / (2j * np.pi * m)
        back = power.conj().T
        for sign, block, weight in ((1, power, c), (-1, back, np.conj(c))):
            start = n if sign > 0 else n - 2 * m
            for k in range(start, start + 2 * m):
                if k % 2 != (0 if sign > 0 else 1):
                    continue
                row, col = (k - 2 * m, k) if sign > 0 else (k, k + 2 * m)
                assert row < n <= col and (row, col) not in used
                used.add((row, col))
                worst = max(worst, abs(abs(block[row, col]) - np.prod(rho[row:col])))
                x[row, col] += weight * block[row, col]
    full = p[:n, n:]
    v = np.linalg.norm(full) ** 2
    bound = 8 * top / (np.pi ** 2 * size) + 2 * n / (np.pi ** 2 * top)
    return worst, np.linalg.norm(x) ** 2 - np.log(size) / np.pi ** 2, np.linalg.norm(full - x[:n, n:]) ** 2, bound, v


if __name__ == "__main__":
    print("    N  runs | path mismatch  mean |X|^2-lnN/pi^2  mean |Y|^2 (bound)  sd V   sd sqrtV-sqrt(lnN)/pi")
    for size, runs in ((40, 1000), (80, 600), (160, 300), (320, 100)):
        rng = np.random.default_rng([47, size])
        res = np.array([one(size, rng) for _ in range(runs)])
        v = res[:, 4]
        print("%5d %5d | %.1e        %8.4f          %.4f (%.3f)      %.4f  %.4f" % (
            size, runs, res[:, 0].max(), res[:, 1].mean(), res[:, 2].mean(), res[0, 3], v.std(),
            (np.sqrt(v) - np.sqrt(np.log(size)) / np.pi).std()), flush=True)
