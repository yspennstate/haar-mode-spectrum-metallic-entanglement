"""All data figures of the paper.  python figures.py [name ...]

The circuit: one period U = L M of blocks [[conj(a), r], [r, -a]] on bonds 0,2,4,... (L) and 1,3,5,... (M) of a chain
of N modes, r = sqrt(1 - |a|^2), with independent |a_k|^2 ~ Beta(1, N-1-k) and uniform phases, a_{N-1} on the circle.
"""
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = pathlib.Path(__file__).with_name("figs")
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 10, "figure.figsize": (6.0, 3.2), "savefig.bbox": "tight", "legend.frameon": False})
FIGS = {}
BLUE, ORANGE, GREEN, GREY = "#1f4e9c", "#d2691e", "#2e7d32", "0.55"


def figure(f):
    FIGS[f.__name__] = f
    return f


def save(name):
    plt.savefig(OUT / (name + ".pdf"))
    plt.close("all")


# ---------------------------------------------------------------- the model

def period(alpha):
    size = alpha.size
    layers = [np.eye(size, dtype=complex), np.eye(size, dtype=complex)]
    for k, a in enumerate(alpha):
        m = layers[k % 2]
        if k == size - 1:
            m[k, k] = np.conj(a)
            continue
        rho = np.sqrt(max(0.0, 1 - abs(a) ** 2))
        m[k, k], m[k, k + 1], m[k + 1, k], m[k + 1, k + 1] = np.conj(a), rho, rho, -a
    return layers[0] @ layers[1]


def coefficients(size, rng, kind="kn"):
    phase = np.exp(2j * np.pi * rng.random(size))
    if kind == "kn":
        a = np.sqrt(rng.beta(1, np.maximum(size - 1 - np.arange(size), 1e-9))) * phase
    elif kind == "clean":
        a = np.zeros(size, dtype=complex)
    elif kind == "uniform":
        a = np.sqrt(rng.random(size)) * phase
    else:
        a = np.sqrt(1 - 0.02 * rng.random(size)) * phase
    a[-1] = phase[-1]
    return a


def circuit(size, rng, kind="kn"):
    return period(coefficients(size, rng, kind))


def haar(size, rng):
    q, r = np.linalg.qr(rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size)))
    d = np.diagonal(r)
    return q * (d / np.abs(d))


def modes(u):
    z, v = np.linalg.eig(u)
    v = v / np.linalg.norm(v, axis=0)
    order = np.argsort(np.angle(z))
    return np.angle(z[order]), v[:, order]


def filled(theta, start, ell):
    return np.mod(theta - start, 2 * np.pi) < ell


def occupation(u, start=0.3, ell=np.pi, n=None):
    """Eigenvalues of the correlation matrix of the first n modes."""
    theta, v = modes(u)
    n = n or u.shape[0] // 2
    f = v[:, filled(theta, start, ell)]
    f, _ = np.linalg.qr(f)
    return np.clip(np.linalg.eigvalsh(f[:n] @ f[:n].conj().T), 0, 1)


def variance(p):
    return float((p * (1 - p)).sum())


def entropy(p):
    q = np.clip(p, 1e-15, 1 - 1e-15)
    return float(-(q * np.log(q) + (1 - q) * np.log(1 - q)).sum())


def leakage(u, n, mmax):
    """L(m) = ||Pi U^m (1 - Pi)||^2 for m = 1..mmax."""
    block = u[:, n:].copy()
    out = np.empty(mmax)
    for m in range(mmax):
        out[m] = np.linalg.norm(block[:n]) ** 2
        block = u @ block
    return out


_CACHE = {}


def samples(size, runs, kind="kn", ell=np.pi):
    """(V, S) of the half chain for independent circuits."""
    key = (size, runs, kind, ell)
    # each size is saved as soon as it is done, so a stopped run keeps what it had
    path = OUT.parent / "data" / ("%s_%d_%d_%d.npy" % (kind, size, runs, int(1000 * ell)))
    if key not in _CACHE and path.exists():
        _CACHE[key] = np.load(path)
    if key not in _CACHE:
        rng = np.random.default_rng([size, runs, len(kind), int(1000 * ell)])
        out = []
        for _ in range(runs):
            u = haar(size, rng) if kind == "haar" else circuit(size, rng, kind)
            p = occupation(u, rng.random() * 2 * np.pi if kind in ("haar", "clean") else 0.3, ell)
            out.append((variance(p), entropy(p)))
        _CACHE[key] = np.array(out)
        path.parent.mkdir(exist_ok=True)
        np.save(path, _CACHE[key])
    return _CACHE[key]


SIZES = ((16, 1500), (32, 800), (64, 400), (128, 150), (256, 50))


# ---------------------------------------------------------------- spectrum

@figure
def profile():
    size = 128
    k = np.arange(size - 1)
    fig, ax = plt.subplots()
    ax.semilogy(k, 1 / (size - k), color=BLUE, label=r"mean of $|\alpha_k|^2$")
    rng = np.random.default_rng(1)
    ax.semilogy(k, np.abs(coefficients(size, rng))[:-1] ** 2, ".", color=ORANGE, label="one circuit")
    ax.set_xlabel("bond $k$")
    ax.set_ylabel(r"$|\alpha_k|^2$")
    ax.set_ylim(1e-5, 1.5)
    ax.legend()
    save("profile")


@figure
def phases():
    rng = np.random.default_rng(2)
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 3.0), subplot_kw={"aspect": "equal"})
    for ax, u, name, c in zip(axes, (circuit(64, rng), haar(64, rng)), ("two layers", "Haar unitary"), (BLUE, ORANGE)):
        t = modes(u)[0]
        ax.plot(np.cos(t), np.sin(t), ".", color=c)
        ax.set_title(name, fontsize=10)
        ax.axis("off")
    save("phases")


@figure
def spacing():
    rng = np.random.default_rng(3)
    fig, ax = plt.subplots()
    bins = np.linspace(0, 3.2, 26)
    for make, name, style in ((circuit, "two layers", BLUE), (haar, "Haar unitary", ORANGE)):
        gaps = []
        for _ in range(600):
            t = modes(make(48, rng))[0]
            gaps.extend(np.diff(np.append(t, t[0] + 2 * np.pi)) * 48 / (2 * np.pi))
        ax.hist(gaps, bins, density=True, histtype="step", color=style, label=name, lw=1.4)
    s = np.linspace(0, 3.2, 200)
    ax.plot(s, 32 / np.pi ** 2 * s ** 2 * np.exp(-4 * s ** 2 / np.pi), "k--", lw=1, label="Wigner surmise")
    ax.set_xlabel("eigenphase spacing / mean spacing")
    ax.set_ylabel("density")
    ax.legend()
    save("spacing")


@figure
def formfactor():
    size, rng = 24, np.random.default_rng(4)
    fig, ax = plt.subplots()
    m = np.arange(1, 41)
    for make, name, mark, c in ((circuit, "two layers", "o", BLUE), (haar, "Haar unitary", "x", ORANGE)):
        acc = np.zeros(m.size)
        for _ in range(3000):
            t = modes(make(size, rng))[0]
            acc += np.abs(np.exp(1j * np.outer(m, t)).sum(axis=1)) ** 2
        ax.plot(m, acc / 3000, mark, color=c, ms=4, label=name, mfc="none")
    ax.plot(m, np.minimum(m, size), "k-", lw=0.8, label=r"$\min(m,N)$")
    ax.set_xlabel("$m$")
    ax.set_ylabel(r"average of $|\mathrm{tr}\,U^m|^2$")
    ax.legend()
    save("formfactor")


# ---------------------------------------------------------------- modes and states

@figure
def mode_profile():
    rng = np.random.default_rng(5)
    size = 256
    fig, axes = plt.subplots(2, 1, figsize=(6.0, 3.8), sharex=True)
    for ax, u, name, c in zip(axes, (circuit(size, rng), haar(size, rng)), ("two layers", "Haar unitary"),
                              (BLUE, ORANGE)):
        v = modes(u)[1]
        ax.plot(np.abs(v[:, size // 3]) ** 2 * size, color=c, lw=0.8)
        ax.set_ylabel(r"$N|u(k)|^2$")
        ax.text(0.01, 0.82, name, transform=ax.transAxes)
    axes[-1].set_xlabel("mode $k$")
    save("mode_profile")


@figure
def correlation():
    rng = np.random.default_rng(6)
    size = 96
    fig, axes = plt.subplots(1, 3, figsize=(6.2, 2.3), sharey=True)
    for ax, u, name in zip(axes, (circuit(size, rng, "clean"), circuit(size, rng), haar(size, rng)),
                           ("clean wire", "two layers", "Haar unitary")):
        theta, v = modes(u)
        f = v[:, filled(theta, 0.3, np.pi)]
        im = ax.imshow(np.abs(f @ f.conj().T), cmap="viridis", vmin=0, vmax=0.35)
        ax.set_title(name, fontsize=9)
        ax.set_xticks([0, size // 2])
        ax.set_yticks([0, size // 2])
    fig.colorbar(im, ax=axes, shrink=0.8)
    save("correlation")


@figure
def occupations():
    rng = np.random.default_rng(7)
    size = 256
    fig, ax = plt.subplots()
    for u, name, c in ((circuit(size, rng, "clean"), "clean wire", GREEN), (circuit(size, rng), "two layers", BLUE),
                       (haar(size, rng), "Haar unitary", ORANGE)):
        ax.plot(occupation(u), ".", color=c, ms=3, label=name)
    ax.set_xlabel("index")
    ax.set_ylabel("eigenvalue of the correlation matrix")
    ax.legend()
    save("occupations")


@figure
def entropy_size():
    fig, ax = plt.subplots()
    n = np.array([s for s, _ in SIZES])
    for kind, name, mark, c in (("haar", "Haar unitary", "s", ORANGE), ("kn", "two layers", "o", BLUE),
                                ("clean", "clean wire", "x", GREEN)):
        ax.plot(n, [samples(s, r, kind)[:, 1].mean() for s, r in SIZES], mark + "-", color=c, label=name, mfc="none")
    ax.plot(n, (np.log(2) - 0.5) * n, ":", color="k", lw=0.8, label=r"$(\ln 2-\frac{1}{2})N$")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(n, [str(s) for s in n])
    ax.set_xlabel("$N$")
    ax.set_ylabel("entropy of the half chain")
    ax.legend()
    save("entropy_size")


@figure
def variance_size():
    fig, ax = plt.subplots()
    n = np.array([s for s, _ in SIZES])
    v = [samples(s, r)[:, 0] for s, r in SIZES]
    ax.errorbar(n, [x.mean() for x in v], [x.std() / np.sqrt(x.size) for x in v], fmt="o", color=BLUE,
                label="two layers", mfc="none")
    ax.plot(n, np.log(n) / np.pi ** 2 + 0.025, color="k", lw=0.8, label=r"$\pi^{-2}\ln N+0.025$")
    ax.plot(n, [samples(s, r, "clean")[:, 0].mean() for s, r in SIZES], "x-", color=GREEN, label="clean wire")
    ax.set_xscale("log", base=2)
    ax.set_xticks(n, [str(s) for s in n])
    ax.set_xlabel("$N$")
    ax.set_ylabel("number variance $V$")
    ax.legend()
    save("variance_size")


@figure
def ratio():
    fig, ax = plt.subplots()
    n = np.array([s for s, _ in SIZES])
    s_ = np.array([samples(s, r)[:, 1].mean() for s, r in SIZES])
    v = np.array([samples(s, r)[:, 0].mean() for s, r in SIZES])
    ax.plot(n, s_ / v, "o-", color=BLUE, label=r"$\mathrm{E}S/\mathrm{E}V$")
    ax.axhline(np.pi ** 2 / 3, color="k", lw=0.8, ls="--", label=r"$\pi^2/3$")
    ax.axhline(4 * np.log(2), color=GREY, lw=0.8, ls=":", label=r"$4\ln 2$, the lower limit")
    ax.set_xscale("log", base=2)
    ax.set_xticks(n, [str(s) for s in n])
    ax.set_ylim(2.5, 4.2)
    ax.set_xlabel("$N$")
    ax.legend()
    save("ratio")


@figure
def variance_spread():
    fig, ax = plt.subplots()
    for size, runs, c in ((32, 800, GREY), (64, 400, ORANGE), (128, 150, BLUE)):
        ax.hist(samples(size, runs)[:, 0], np.linspace(0.2, 0.9, 29), density=True, histtype="step", color=c,
                label="$N=%d$" % size, lw=1.3)
    ax.set_xlabel("$V$ of one circuit")
    ax.set_ylabel("density")
    ax.legend()
    save("variance_spread")


@figure
def window_position():
    rng = np.random.default_rng(8)
    size = 128
    fig, ax = plt.subplots()
    starts = np.linspace(0, 2 * np.pi, 600)
    for kind, name, c in (("kn", "two layers, circuit 1", BLUE), ("kn", "two layers, circuit 2", ORANGE),
                          ("clean", "clean wire", GREEN)):
        theta, v = modes(circuit(size, rng, kind))
        m = np.abs(v[:64].conj().T @ v[:64]) ** 2
        ax.plot(starts, [m[np.ix_(filled(theta, s, np.pi), ~filled(theta, s, np.pi))].sum() for s in starts],
                color=c, lw=0.8, label=name)
    ax.set_xlabel(r"position $\theta$ of the window")
    ax.set_ylabel(r"$V(\theta)$")
    ax.set_ylim(0.2, 1.1)
    ax.legend(ncol=3, fontsize=8)
    save("window_position")


@figure
def window_width():
    ells = np.pi * np.array([0.1, 0.2, 0.35, 0.5, 0.7, 1.0, 1.3, 1.5, 1.8])
    fig, ax = plt.subplots()
    for size, runs, c, mark in ((64, 1200, ORANGE, "s"), (128, 500, BLUE, "o")):
        rng = np.random.default_rng([9, size])
        acc = np.zeros(ells.size)
        for _ in range(runs):
            theta, v = modes(circuit(size, rng))
            m = np.abs(v[:size // 2].conj().T @ v[:size // 2]) ** 2
            for i, ell in enumerate(ells):
                f = filled(theta, 0.3, ell)
                acc[i] += m[np.ix_(f, ~f)].sum()
        acc /= runs
        ax.plot(ells / np.pi, acc - acc[5], mark, color=c, label="$N=%d$" % size, mfc="none")
    x = np.linspace(0.06, 1.9, 300)
    ax.plot(x, np.log(np.sin(np.pi * x / 2)) / np.pi ** 2, "k-", lw=0.8, label=r"$\pi^{-2}\ln\sin(\ell/2)$")
    ax.set_xlabel(r"window width $\ell/\pi$")
    ax.set_ylabel(r"$\mathrm{E}V(\ell)-\mathrm{E}V(\pi)$")
    ax.legend()
    save("window_width")


# ---------------------------------------------------------------- transport and the identity

@figure
def light_cone():
    rng = np.random.default_rng(10)
    size = 96
    fig, axes = plt.subplots(1, 3, figsize=(6.2, 2.4), sharey=True)
    u = circuit(size, rng)
    for ax, m in zip(axes, (4, 12, 24)):
        ax.imshow(np.abs(np.linalg.matrix_power(u, m)) ** 0.5, cmap="magma_r", vmin=0, vmax=1)
        ax.set_title("$m=%d$" % m, fontsize=9)
        ax.axhline(size / 2, color=BLUE, lw=0.5)
        ax.axvline(size / 2, color=BLUE, lw=0.5)
        ax.set_xticks([0, size // 2])
    axes[0].set_yticks([0, size // 2])
    save("light_cone")


def mean_leakage(size, runs, mmax, seed):
    rng = np.random.default_rng([seed, size])
    return sum(leakage(circuit(size, rng), size // 2, mmax) for _ in range(runs)) / runs


@figure
def leakage_bounds():
    size = 160
    m = np.arange(1, 161)
    mean = mean_leakage(size, 300, m.size, 11)
    fig, ax = plt.subplots()
    ax.plot(m, mean, color=BLUE, label=r"average of $L(m)$, two layers")
    short = m[:size // 10]
    ax.fill_between(short, short * (1 - 4 * short / size), short, color=BLUE, alpha=0.15,
                    label="proved for $m\\leq N/10$")
    ax.plot(m, np.minimum(m, size // 2), ":", color="k", lw=0.9, label="upper bound $\\min(m,n)$")
    ax.plot(m, leakage(circuit(size, np.random.default_rng(0), "clean"), size // 2, m.size), color=GREEN, lw=0.8,
            label="clean wire")
    ax.set_xlabel("number of periods $m$")
    ax.set_ylabel("$L(m)$")
    ax.set_ylim(0, 90)
    ax.legend(fontsize=8)
    save("leakage_bounds")


@figure
def leakage_slope():
    fig, ax = plt.subplots()
    for size, runs, c in ((64, 1500, GREY), (128, 500, ORANGE), (256, 120, BLUE)):
        m = np.arange(1, size + 1)
        ax.plot(m / size, mean_leakage(size, runs, size, 12) / m, color=c, label="$N=%d$" % size)
    ax.axhline(1, color="k", lw=0.6, ls="--")
    ax.set_xlabel("$m/N$")
    ax.set_ylabel(r"average of $L(m)$, divided by $m$")
    ax.legend()
    save("leakage_slope")


@figure
def identity():
    rng = np.random.default_rng(13)
    size, n = 64, 32
    fig, ax = plt.subplots()
    for kind, name, c in (("kn", "two layers", BLUE), ("uniform", "uniform random gates", ORANGE),
                          ("clean", "clean wire", GREEN)):
        u = circuit(size, rng, kind)
        theta, v = modes(u)
        m2 = np.abs(v[:n].conj().T @ v[:n]) ** 2
        d = np.abs(np.angle(np.exp(1j * (theta[:, None] - theta[None, :]))))
        target = (m2 * d).sum() / (2 * np.pi)
        k = np.arange(1, 3001)
        partial = np.cumsum((1 - np.cos(k * np.pi)) * leakage(u, n, k.size) / k ** 2) / np.pi ** 2
        ax.semilogx(k, partial, color=c, label=name)
        ax.axhline(target, color=c, lw=0.7, ls="--")
    ax.set_xlabel("terms kept in the sum over $m$")
    ax.set_ylabel("sum; dashed: average over the window")
    ax.legend()
    save("identity")


@figure
def weights():
    d = np.linspace(-np.pi, np.pi, 600)
    fig, ax = plt.subplots()
    ax.plot(d / np.pi, np.abs(d) / (2 * np.pi), "k", lw=1.2, label=r"$p(\delta)$, $\ell=\pi$")
    for terms, c in ((1, GREY), (5, ORANGE), (21, BLUE)):
        k = np.arange(1, terms + 1)
        ax.plot(d / np.pi, ((1 - np.cos(k * np.pi))[:, None] * (1 - np.cos(np.outer(k, d))) /
                            k[:, None] ** 2).sum(axis=0) / np.pi ** 2, color=c, lw=0.9, label="%d terms" % terms)
    ax.set_xlabel(r"$\delta/\pi$")
    ax.set_ylabel("probability that the window separates")
    ax.legend()
    save("weights")


@figure
def transfer():
    rng = np.random.default_rng(14)
    size = 128
    m = np.arange(1, 65)
    fig, ax = plt.subplots()
    for i, c in enumerate((BLUE, ORANGE, GREEN)):
        ax.plot(m, leakage(circuit(size, rng), 64, m.size), color=c, lw=1, label="circuit %d" % (i + 1))
    ax.plot(m, m, "k--", lw=0.7, label="$m$")
    ax.set_xlabel("periods $m$ after the domain wall is released")
    ax.set_ylabel("charge found in $A$")
    ax.legend()
    save("transfer")


@figure
def families():
    fig, ax = plt.subplots()
    sizes = (16, 32, 64, 128, 256)
    for kind, name, c, mark in (("clean", "clean wire", GREEN, "x"), ("kn", "two layers", BLUE, "o"),
                                ("uniform", "uniform random gates", ORANGE, "s"),
                                ("strong", "nearly closed gates", GREY, "d")):
        ax.plot(sizes, [samples(s, max(20, 1600 // s), kind)[:, 0].mean() for s in sizes], mark + "-", color=c,
                label=name, mfc="none")
    n = np.array(sizes)
    ax.plot(n, 2 / np.pi ** 2 * (np.log(n / 2) + 2.3), "k:", lw=0.9, label="bound for every circuit (average over window)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes, [str(s) for s in sizes])
    ax.set_xlabel("$N$")
    ax.set_ylabel("$V$")
    ax.set_ylim(0, 1.8)
    ax.legend(fontsize=8)
    save("families")


# ---------------------------------------------------------------- singular values and return probabilities

@figure
def singular_values():
    rng = np.random.default_rng(15)
    size = 256
    fig, ax = plt.subplots()
    for u, name, c in ((circuit(size, rng), "two layers", BLUE), (haar(size, rng), "Haar unitary", ORANGE)):
        theta, v = modes(u)
        f = filled(theta, 0.3, np.pi)
        x = v[:, f].conj().T[:, :size // 2] @ v[:size // 2][:, ~f]
        s = np.linalg.svd(x, compute_uv=False)
        ax.semilogy(np.arange(1, 41), s[:40], "o", ms=3, color=c, label=name)
        if name == "two layers":
            ends = np.array([0.3, 0.3 + np.pi])
            delta = np.abs(np.angle(np.exp(1j * (theta[:, None] - ends[None, :])))).min()
            big = np.log(4 * np.pi ** 2 / delta ** 2)
            k = np.arange(0, 20)
            ax.semilogy(2 * k + 1, np.minimum(4 * np.exp(-np.pi ** 2 * k / big), 1) * 0.5, color="k", lw=0.8,
                        label="bound of Lemma 6.1")
    ax.set_ylim(1e-12, 2)
    ax.set_xlabel("index")
    ax.set_ylabel(r"singular values of $P\,\Pi\,(1-P)$")
    ax.legend()
    save("singular_values")


@figure
def returns():
    rng = np.random.default_rng(16)
    size = 64
    s = 0.9
    sites = np.arange(0, size, 4)
    mmax = 120
    acc = np.zeros(sites.size)
    for _ in range(600):
        theta, v = modes(circuit(size, rng))
        w = np.abs(v[sites]) ** 2
        g = w @ np.exp(1j * np.outer(theta, np.arange(1, mmax + 1)))
        acc += (np.abs(g) ** 2) @ (s ** np.arange(1, mmax + 1))
    q = size - sites
    m = np.arange(1, mmax + 1)
    bound = [(s ** m * (qq + np.minimum(m, qq)) / (qq * (qq + 1.0))).sum() for qq in q]
    fig, ax = plt.subplots()
    ax.semilogy(sites, acc / 600, "o", color=BLUE, label=r"$\sum_m s^m\,\mathrm{E}|\langle e_n,U^me_n\rangle|^2$",
                mfc="none")
    ax.semilogy(sites, bound, "k-", lw=0.8, label="bound of Theorem 7.1")
    ax.set_xlabel("site $n$")
    ax.set_title("$N=64$, $s=0.9$", fontsize=10)
    ax.legend()
    save("returns")


@figure
def ipr():
    fig, ax = plt.subplots()
    for size, runs, c in ((32, 1000, GREY), (64, 500, ORANGE), (128, 200, BLUE)):
        rng = np.random.default_rng([17, size])
        acc = np.zeros(size)
        for _ in range(runs):
            acc += (np.abs(modes(circuit(size, rng))[1]) ** 4).sum(axis=1)
        x = np.arange(size) / size
        ax.semilogy(x, acc / runs * size, color=c, label="$N=%d$" % size)
        ax.semilogy(x, 2 * size / (size - np.arange(size) + 1.0), ls=":", color=c, lw=0.9)
    ax.set_xlabel("site $n/N$")
    ax.set_ylabel(r"$N\,\mathrm{E}\sum_j|u_j(n)|^4$")
    ax.legend()
    save("ipr")


@figure
def typical():
    fig, ax = plt.subplots()
    sizes = (32, 64, 128, 256, 512, 1024)
    rng = np.random.default_rng(31)
    line = []
    for size in sizes:
        n = size // 2
        d = np.arange(n)[:, None] - np.arange(n)[None, :]
        block = np.where(d == 0, 0.5, np.sin(np.pi * d / 2) / (np.pi * np.where(d == 0, 1, d)))
        line.append(entropy(np.linalg.eigvalsh(block)))
        if size <= 512:
            s = [entropy(occupation(circuit(size, rng), 0.3)) for _ in range(40)]
            ax.plot(size * np.exp(0.05 * (rng.random(40) - 0.5)), s, ".", color=BLUE, ms=3, alpha=0.7,
                    label="one circuit each" if size == 32 else None)
    ax.plot(sizes, line, "-", color=GREEN, label="block of the clean chain")
    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes, [str(s) for s in sizes])
    ax.set_xlabel("$N$")
    ax.set_ylabel("entropy of the half chain")
    ax.legend()
    save("typical")


if __name__ == "__main__":
    names = sys.argv[1:] or list(FIGS)
    for name in names:
        FIGS[name]()
        print(name, flush=True)
