"""Half chain of the two layer circuit against a block of n sites of the infinite clean chain.

Embedding: site j goes to kappa(j) = (j + 1) / 2 for odd j and -j / 2 for even j.
Checked: E ||Y - Y_inf||^2 bounded, |S - S_inf| <= 4 ||Y - Y_inf|| sqrt(Phi(Y) + Phi(Y_inf)),
where Phi = sum sigma^2 ln^2(e / sigma). The clean block is computed without truncation. Width pi, random window.
Also printed: the limits of Corollary (spectrum) for Renyi orders 1/2, 2, 5 against (1 + 1/nu) / 6.
"""
import numpy as np

rng = np.random.default_rng(7)
ELL = np.pi


def circuit(N):
    k = np.arange(N - 1)
    r2 = rng.beta(1.0, N - k - 1.0)
    al = np.sqrt(r2) * np.exp(2j * np.pi * rng.random(N - 1))
    last = np.exp(2j * np.pi * rng.random())
    L = np.zeros((N, N), complex)
    M = np.zeros((N, N), complex)
    M[0, 0] = 1
    for j in range(N - 1):
        a = al[j]
        rho = np.sqrt(1 - abs(a) ** 2)
        T = L if j % 2 == 0 else M
        T[j:j + 2, j:j + 2] = [[np.conj(a), rho], [rho, -a]]
    T = L if (N - 1) % 2 == 0 else M
    T[N - 1, N - 1] = np.conj(last)
    return L @ M


def coef(d, a):
    d = np.asarray(d, float)
    safe = np.where(d == 0, 1.0, d)
    c = (1 - np.exp(-1j * safe * ELL)) / (2j * np.pi * safe)
    return np.where(d == 0, ELL / (2 * np.pi), c) * np.exp(-1j * d * a)


def stats(t):
    t = np.clip(t, 1e-16, 1 - 1e-16)
    s = np.sqrt(t * (1 - t))
    S = float(-np.sum(t * np.log(t) + (1 - t) * np.log(1 - t)))
    return S, float(np.sum(s ** 2)), float(np.sum(s ** 2 * np.log(np.e / s) ** 2))


if __name__ == "__main__":
    for N, reps in ((32, 600), (64, 400), (128, 200), (256, 80)):
        n = N // 2
        j = np.arange(N)
        kappa = np.where(j % 2 == 1, (j + 1) // 2, -(j // 2))
        d = kappa[:n, None] - kappa[None, n:]
        inside = kappa[:n, None] - kappa[None, :n]
        Sl, Vl, Fl = stats(np.linalg.eigvalsh(coef(inside, 0.0)))
        out = []
        worst = 0.0
        for _ in range(reps):
            a = 2 * np.pi * rng.random()
            w, U = np.linalg.eig(circuit(N))
            U, _ = np.linalg.qr(U[:, np.argsort(np.angle(w))])
            th = np.sort(np.angle(w))
            Q = U[:, ((th - a) % (2 * np.pi)) < ELL]
            S, V, F = stats(np.linalg.eigvalsh(Q[:n] @ Q[:n].conj().T))
            Y = Q[:n] @ Q[n:].conj().T
            d2 = V + Vl - 2 * float(np.real(np.vdot(coef(d, a), Y)))
            worst = max(worst, abs(S - Sl) / (4 * np.sqrt(d2 * (F + Fl))))
            out.append((d2, S - Sl, F, np.sqrt(V) - np.sqrt(Vl)))
        r = np.array(out)
        print("N=%d reps=%d |Y-Yinf|^2 mean %.3f max %.3f | S-Sinf mean %.3f sd %.3f | Sinf-lnN/3 %.4f | Phi %.3f Phiinf "
              "%.3f | sqrtV-sqrtVinf mean %.3f sd %.3f | worst ratio %.3f"
              % (N, reps, r[:, 0].mean(), r[:, 0].max(), r[:, 1].mean(), r[:, 1].std(), Sl - np.log(N) / 3,
                 r[:, 2].mean(), Fl, r[:, 3].mean(), r[:, 3].std(), worst), flush=True)

    t = (np.arange(1, 2000001) - 0.5) / 2000000
    for nu in (0.5, 2.0, 5.0):
        h = np.log(t ** nu + (1 - t) ** nu) / (1 - nu)
        print("Renyi order %g: integral / pi^2 = %.5f, (1 + 1/nu)/6 = %.5f"
              % (nu, np.mean(h / (t * (1 - t))) / np.pi ** 2, (1 + 1 / nu) / 6))
