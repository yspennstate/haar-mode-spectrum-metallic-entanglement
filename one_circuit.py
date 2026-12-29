"""Window averaged variance of single circuits, from the eigenvectors, against pi^-2 ln N.

V_bar = sum_{j,k} M_jk p(theta_j - theta_k), the average over the arc position computed exactly from one circuit:
M_jk = |<u_j, Pi u_k>|^2, p(d) = P(exactly one of two points at angular distance d falls in the arc), taken one
ordering: p(d) = min(d, 2pi - d, l, 2pi - l) / 2pi.  Expected (the corollary): V_bar - ln N / pi^2 stays bounded above
for every circuit and its spread does not grow with N.
"""
import numpy as np


def circuit(size, rng):
    phase = np.exp(2j * np.pi * rng.random(size))
    a = np.sqrt(rng.beta(1, np.maximum(size - 1 - np.arange(size), 1e-9))) * phase
    a[-1] = phase[-1]
    layers = [np.eye(size, dtype=complex), np.eye(size, dtype=complex)]
    for k in range(size):
        t = layers[k % 2]
        if k == size - 1:
            t[k, k] = np.conj(a[k])
            continue
        rho = np.sqrt(max(0.0, 1 - abs(a[k]) ** 2))
        t[k, k], t[k, k + 1], t[k + 1, k], t[k + 1, k + 1] = np.conj(a[k]), rho, rho, -a[k]
    return layers[0] @ layers[1]


def v_bar(u, ell=np.pi):
    size = len(u)
    z, vec = np.linalg.eig(u)
    vec = vec / np.linalg.norm(vec, axis=0)
    block = vec[:size // 2]
    m = np.abs(block.conj().T @ block) ** 2
    theta = np.angle(z)
    d = np.mod(theta[:, None] - theta[None, :], 2 * np.pi)
    p = np.minimum(np.minimum(d, 2 * np.pi - d), min(ell, 2 * np.pi - ell)) / (2 * np.pi)
    return float((m * p).sum())


if __name__ == "__main__":
    print("    N  runs |  mean V_bar - lnN/pi^2    std     min      max")
    for size, runs in ((32, 3000), (64, 1500), (128, 600), (256, 200), (512, 60)):
        rng = np.random.default_rng([43, size])
        x = np.array([v_bar(circuit(size, rng)) for _ in range(runs)]) - np.log(size) / np.pi ** 2
        print("%5d %5d |          %8.4f        %.4f  %.4f  %.4f" % (size, runs, x.mean(), x.std(), x.min(), x.max()),
              flush=True)
