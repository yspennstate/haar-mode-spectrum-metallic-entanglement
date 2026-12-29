"""Checks of the window identity and of the logarithmic law.

A = first n sites, V(start) = number variance of A when the eigenphases in (start, start + ell) are filled.
  (I)   mean over start of V  =  pi^-2 sum_{m>=1} (1 - cos m ell) L(m) / m^2,     L(m) = ||Pi U^m (1 - Pi)||^2
  (II)  Killip-Nenciu circuit: E|C^m_{j-2m,j}|^2 = (N-j)/(N-j+2m) for even j (sites counted from 0)
  (III) Killip-Nenciu circuit: E V at a FIXED window = ln N / pi^2 + const
(I) is compared with a quadrature over start that does not use it.
"""
import numpy as np

from check_window_bound import family

rng = np.random.default_rng(17)


def pieces(u, n):
    z, v = np.linalg.eig(u)
    v = v / np.linalg.norm(v, axis=0)
    return np.angle(z), np.abs(v[:n].conj().T @ v[:n]) ** 2


def direct(theta, m, start, ell):
    fill = np.mod(theta - start, 2 * np.pi) < ell
    return m[np.ix_(fill, ~fill)].sum()


def exact_mean(theta, m, ell):
    d = np.abs(np.angle(np.exp(1j * (theta[:, None] - theta[None, :]))))
    return (m * np.minimum(d, min(ell, 2 * np.pi - ell))).sum() / (2 * np.pi)


def series(u, n, ell, terms):
    size = u.shape[0]
    power = np.eye(size, dtype=complex)
    total = 0.0
    for k in range(1, terms + 1):
        power = u @ power
        total += (1 - np.cos(k * ell)) * np.linalg.norm(power[:n, n:]) ** 2 / k ** 2
    return total / np.pi ** 2


print("(I) one circuit of each kind, N = 48: series (4000 terms) against quadrature over 4000 starts")
for name in ("Haar spectrum (Killip-Nenciu)", "clean", "uniform random |a|^2"):
    u = family(name, 48)
    theta, m = pieces(u, 24)
    for ell in (np.pi, 1.1):
        quad = np.mean([direct(theta, m, s, ell) for s in (np.arange(4000) + 0.5) * 2 * np.pi / 4000])
        print("  %-30s ell %.2f  series %.4f  quadrature %.4f" % (name, ell, series(u, 24, ell, 4000), quad))

print("(II) N = 40, m = 5, 20000 circuits")
size, m_, acc = 40, 5, np.zeros(3)
js = (20, 26, 30)
for _ in range(20000):
    u = family("Haar spectrum (Killip-Nenciu)", size)
    p = np.linalg.matrix_power(u, m_)
    acc += [abs(p[j - 2 * m_, j]) ** 2 for j in js]
for j, got in zip(js, acc / 20000):
    print("  j %d  measured %.4f  formula %.4f" % (j, got, (size - j) / (size - j + 2 * m_)))

print("(III) half chain, window (0.3, 0.3 + pi) FIXED")
print("      N   runs   E V      s.e.    E V - ln N / pi^2")
for size, runs in ((32, 4000), (64, 2000), (128, 600), (256, 150), (512, 40)):
    vals = []
    for _ in range(runs):
        theta, m = pieces(family("Haar spectrum (Killip-Nenciu)", size), size // 2)
        vals.append(direct(theta, m, 0.3, np.pi))
    vals = np.array(vals)
    print("  %5d  %5d  %.4f  %.4f  %.4f" % (size, runs, vals.mean(), vals.std() / np.sqrt(runs),
                                          vals.mean() - np.log(size) / np.pi ** 2), flush=True)
