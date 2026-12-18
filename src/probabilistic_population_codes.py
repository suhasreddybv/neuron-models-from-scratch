"""Probabilistic population codes and optimal cue combination
(Ma, Beck, Latham & Pouget 2006).

Model. N neurons with preferred stimuli s_i = -pi + 2 pi i / N tile a
circular stimulus s (an angle; reported in degrees). Neuron i has von Mises
tuning with gain g and baseline b,

    f_i(s) = b + g exp(kappa (cos(s - s_i) - 1)),

and on each trial emits a Poisson spike count r_i ~ Poisson(f_i(s)) in a
unit window (g and b are expected counts). With a flat prior, the posterior
over s is

    p(s | r) = exp( sum_i r_i log f_i(s) - sum_i f_i(s) ) / Z(r).

For b = 0 the response is "Poisson-like" in the sense of Ma et al.: the
kernel h_i(s) = log f_i(s) = log g + kappa cos(s - s_i) - kappa does not
depend on the gain, and sum_i f_i(s) does not depend on s for uniform tiling
(up to terms of order I_N(kappa)), so

    p(s | r) proportional to exp(kappa Re[R e^{-is}]),  R = sum_i r_i e^{i s_i},

a von Mises density with mean arg R and concentration K = kappa |R|. Gain
sets reliability: more spikes, larger K, narrower posterior.

Cue combination (Ma et al. 2006, eq. 4 and fig. 2). Two cues about the same
s drive the same population with gains g1 and g2 (e.g. a visual cue and an
auditory cue of different reliability). If a downstream population simply
sums the two responses, r3 = r1 + r2, then for b = 0

    p(s | r3) proportional to p(s | r1) p(s | r2),

which is Bayes-optimal combination; in the Gaussian limit the posterior
variances combine as 1/sigma3^2 = 1/sigma1^2 + 1/sigma2^2, and in a cue
conflict (s1 != s2) the combined estimate is the reliability-weighted mean
w1 s1 + w2 s2, w_k = sigma_k^-2 / (sigma1^-2 + sigma2^-2).

Fisher information and the Cramer-Rao bound. For independent Poisson
neurons I_F(s) = sum_i f_i'(s)^2 / f_i(s), evaluated here as the exact sum;
for b = 0 and dense tiling it equals g kappa N e^{-kappa} I_1(kappa). Any
unbiased estimator has variance >= 1/I_F, and the maximum-likelihood
estimator reaches it as the number of spikes grows (Seung & Sompolinsky
1993). To make the ML check non-trivial the Cramer-Rao study uses b > 0,
where the ML estimate is not the population-vector angle.

Parameters (chosen here; Ma et al. used Gaussian tuning curves on a line and
their exact values were not re-read for this implementation): N = 100,
kappa = 2 (tuning half-width at half-height 38 deg), b = 0, g1 = 4, g2 = 1,
2, 4, 8, 16 expected peak counts, s = 0; cue conflict s1 = -5 deg, s2 = +5
deg. Baseline variant: b = 0.5 per cue (1.0 in the summed code). Cramer-Rao
study: g = 5, b = 1, N = 8 ... 512.

Numerics. There is no time integration: each trial is one Poisson draw per
neuron (exact). Posteriors are evaluated on a uniform grid of 3600 points
(0.1 deg) on the circle, where the trapezoid rule is spectrally accurate for
these smooth periodic densities; posterior mean = circular mean, posterior
variance = E[wrap(s - mean)^2]. ML estimates: maximum of the log-likelihood
on a 0.5 deg grid, then 8 Newton steps on the exact log-likelihood.

Validation:
(1) b = 0: grid posterior vs the von Mises closed form (mean arg R and
    mean resultant length I_1(K)/I_0(K)); posterior of r1 + r2 vs the
    normalised product p(s|r1) p(s|r2), every trial.
(2) Roadmap: posterior variance of the summed code vs
    1/(1/sigma1^2 + 1/sigma2^2) from the single-cue posteriors (trial
    means), and the across-trial variance of the summed-code estimate vs the
    same combination of single-cue estimate variances, 5 gain ratios,
    tolerance 5%.
(3) Cue conflict: weight of cue 1 in the combined estimate vs the
    reliability weight, tolerance 0.02.
(4) Roadmap: variance of the ML estimate vs the Cramer-Rao bound 1/I_F for
    N = 8 ... 512; |var * I_F - 1| < 5% at N = 512.
Reported, not asserted: baseline variant (summed code is no longer exactly
optimal), single-cue posterior variance vs 1/I_F.

RNG: NumPy PCG64 seeded with SEED (printed).
"""

from pathlib import Path
import time as _time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import special                  # validation only (Bessel functions)

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "figures"

# ---------------------------------------------------------------------------
# Parameters
SEED = 2006
N = 100                  # neurons
KAPPA = 2.0              # von Mises tuning concentration
S0 = 0.0                 # stimulus (rad)
G1 = 4.0                 # gain of cue 1 (expected peak count)
G2S = np.array([1.0, 2.0, 4.0, 8.0, 16.0])   # gains of cue 2
B_VARIANT = 0.5          # baseline per cue in the variant
N_TRIALS = 20_000
CONFLICT = np.deg2rad(10.0)                  # s2 - s1
N_GRID = 3600            # posterior grid (0.1 deg)
CR_NS = np.array([8, 16, 32, 64, 128, 256, 512])
CR_GAIN = 5.0
CR_B = 1.0
CR_TRIALS = 20_000
N_COARSE = 720           # ML search grid (0.5 deg)
N_NEWTON = 8
CHUNK = 2000

# Tolerances
COMB_TOL = 0.05          # roadmap: variance of combined posterior within 5%
WEIGHT_TOL = 0.02        # cue-conflict weight, absolute
CR_TOL = 0.05            # |var(ML) I_F - 1| at the largest N
VM_TOL = 1e-9            # grid posterior vs von Mises closed form
PROD_TOL = 1e-9          # posterior of r1 + r2 vs product of posteriors

GRID = -np.pi + 2.0 * np.pi * np.arange(N_GRID) / N_GRID
EGRID = np.exp(1j * GRID)


# ---------------------------------------------------------------------------
# Model
def preferred(n=N):
    return -np.pi + 2.0 * np.pi * np.arange(n) / n


def wrap(x):
    return (x + np.pi) % (2.0 * np.pi) - np.pi


def tuning(s, g, b, n=N, kappa=KAPPA):
    """f_i(s), shape s.shape + (n,)."""
    d = np.asarray(s, float)[..., None] - preferred(n)
    return b + g * np.exp(kappa * (np.cos(d) - 1.0))


def tuning_derivs(s, g, b, n=N, kappa=KAPPA):
    d = np.asarray(s, float)[..., None] - preferred(n)
    e = g * np.exp(kappa * (np.cos(d) - 1.0))
    f = b + e
    f1 = -kappa * np.sin(d) * e
    f2 = kappa * e * (kappa * np.sin(d) ** 2 - np.cos(d))
    return f, f1, f2


def fisher(s, g, b, n=N, kappa=KAPPA):
    """Exact Fisher information sum_i f_i'^2 / f_i."""
    f, f1, _ = tuning_derivs(s, g, b, n, kappa)
    return float(np.sum(f1**2 / f))


def fisher_dense(g, n=N, kappa=KAPPA):
    """b = 0, dense-tiling closed form g kappa N e^-kappa I_1(kappa)."""
    return g * kappa * n * special.ive(1, kappa)


def simulate(s, g, b, n_trials, rng, n=N):
    """Poisson spike counts, shape (n_trials, n)."""
    return rng.poisson(tuning(s, g, b, n), size=(n_trials, n)).astype(float)


def log_post(R, g, b, n=N):
    """Unnormalised log posterior on GRID, flat prior, shape (trials, N_GRID)."""
    F = tuning(GRID, g, b, n)                       # (N_GRID, n)
    return R @ np.log(F).T - F.sum(axis=1)


def normalise(L):
    L = L - L.max(axis=1, keepdims=True)
    P = np.exp(L)
    return P / P.sum(axis=1, keepdims=True)


def post_stats(P):
    """Circular mean, resultant length and variance about the mean."""
    z = P @ EGRID
    mu = np.angle(z)
    var = np.sum(P * wrap(GRID[None, :] - mu[:, None]) ** 2, axis=1)
    return mu, np.abs(z), var


def decode(R, g, b):
    """Posterior statistics, chunked over trials."""
    out = [post_stats(normalise(log_post(R[i:i + CHUNK], g, b)))
           for i in range(0, len(R), CHUNK)]
    return tuple(np.concatenate(x) for x in zip(*out))


def ml_estimate(R, g, b, n):
    """Maximum-likelihood s: coarse grid, then Newton on the exact log-likelihood."""
    coarse = -np.pi + 2.0 * np.pi * np.arange(N_COARSE) / N_COARSE
    F = tuning(coarse, g, b, n)
    s = coarse[np.argmax(R @ np.log(F).T - F.sum(axis=1), axis=1)]
    for _ in range(N_NEWTON):
        f, f1, f2 = tuning_derivs(s, g, b, n)
        d1 = np.sum(R * f1 / f - f1, axis=1)
        d2 = np.sum(R * (f2 / f - (f1 / f) ** 2) - f2, axis=1)
        step = np.where(d2 < 0, -d1 / np.where(d2 < 0, d2, -1.0), 0.0)
        s = wrap(s + np.clip(step, -0.05, 0.05))
    return s


# ---------------------------------------------------------------------------
# Experiments
def simulate_combination(g2, b, rng, s1=S0, s2=S0):
    R1 = simulate(s1, G1, b, N_TRIALS, rng)
    R2 = simulate(s2, g2, b, N_TRIALS, rng)
    R3 = R1 + R2
    d1, d2, d3 = decode(R1, G1, b), decode(R2, g2, b), decode(R3, G1 + g2, 2 * b)
    # optimal = normalised product of the single-cue posteriors
    dp = tuple(np.concatenate(x) for x in zip(*[
        post_stats(normalise(log_post(R1[i:i + CHUNK], G1, b)
                             + log_post(R2[i:i + CHUNK], g2, b)))
        for i in range(0, N_TRIALS, CHUNK)]))
    return dict(R1=R1, R2=R2, R3=R3, d1=d1, d2=d2, d3=d3, dp=dp)


def comb_numbers(sim, s_true=S0):
    v1, v2, v3, vp = (sim[k][2].mean() for k in ("d1", "d2", "d3", "dp"))
    e1, e2, e3 = (np.var(wrap(sim[k][0] - s_true)) for k in ("d1", "d2", "d3"))
    return dict(v1=v1, v2=v2, v3=v3, vp=vp, v_pred=1 / (1 / v1 + 1 / v2),
                e1=e1, e2=e2, e3=e3, e_pred=1 / (1 / e1 + 1 / e2))


def validate():
    rng = np.random.default_rng(SEED)
    print(f"Seed {SEED}; N = {N}, kappa = {KAPPA}, g1 = {G1}, {N_TRIALS} trials per condition")
    res = dict(comb=[], base=[], conflict=[])
    I_err = abs(fisher(S0, 1.0, 0.0) / fisher_dense(1.0) - 1)
    print(f"Fisher information, b = 0: exact sum {fisher(S0, 1.0, 0.0):.6f} g vs dense closed form "
          f"{fisher_dense(1.0):.6f} g (relative {I_err:.1e})")

    # (1)-(2) optimal combination, b = 0
    print("\n1-2. Cue combination, b = 0, s1 = s2 = 0 (variances in deg^2)")
    print("   g2   | post var: cue1   cue2   summed  predicted  err   | est var: cue1   cue2   "
          "summed  predicted  err   | 1/(I1+I2)")
    max_vm, max_prod = 0.0, 0.0
    for g2 in G2S:
        sim = simulate_combination(g2, 0.0, rng)
        # von Mises closed form on the summed code
        Rc = sim["R3"] @ np.exp(1j * preferred())
        K = KAPPA * np.abs(Rc)
        mu, rho, _ = sim["d3"]
        max_vm = max(max_vm, np.max(np.abs(wrap(mu - np.angle(Rc)))),
                     np.max(np.abs(rho - special.ive(1, K) / special.ive(0, K))))
        max_prod = max(max_prod, np.max(np.abs(sim["d3"][2] - sim["dp"][2]) / sim["dp"][2]))
        c = comb_numbers(sim)
        c.update(g2=g2, err_v=c["v3"] / c["v_pred"] - 1, err_e=c["e3"] / c["e_pred"] - 1,
                 crb=1 / (fisher(S0, G1, 0) + fisher(S0, g2, 0)))
        if g2 == G1:
            res["example"] = dict(R1=sim["R1"][0], R2=sim["R2"][0], R3=sim["R3"][0])
        res["comb"].append(c)
        k = np.rad2deg(1) ** 2
        print(f"   {g2:4.1f} |  {c['v1']*k:6.2f} {c['v2']*k:6.2f} {c['v3']*k:6.2f}  {c['v_pred']*k:6.2f}  "
              f"{c['err_v']*100:+5.2f}% |  {c['e1']*k:6.2f} {c['e2']*k:6.2f} {c['e3']*k:6.2f}  "
              f"{c['e_pred']*k:6.2f}  {c['err_e']*100:+5.2f}% | {c['crb']*k:6.2f}")
    res["max_vm"], res["max_prod"] = max_vm, max_prod
    print(f"   grid posterior vs von Mises closed form: max |diff| {max_vm:.1e} "
          f"(mean angle in rad and resultant length)")
    print(f"   summed-code posterior variance vs product of posteriors: max relative {max_prod:.1e}")
    sv = [(c["v1"], c["v1"] * np.rad2deg(1) ** 2) for c in res["comb"]]
    print(f"   single-cue (g = {G1}) posterior variance {sv[0][1]:.3f} deg^2 vs 1/I_F "
          f"{np.rad2deg(1)**2 / fisher(S0, G1, 0):.3f} (ratio {sv[0][0] * fisher(S0, G1, 0):.4f})")

    # Baseline variant (reported)
    print(f"\n   Baseline variant b = {B_VARIANT} per cue: summed code vs optimal product")
    for g2 in G2S:
        sim = simulate_combination(g2, B_VARIANT, rng)
        c = comb_numbers(sim)
        c.update(g2=g2, loss=c["v3"] / c["vp"] - 1, err_v=c["v3"] / c["v_pred"] - 1)
        res["base"].append(c)
        print(f"   g2 = {g2:4.1f}: summed {c['v3']*np.rad2deg(1)**2:6.3f}, product {c['vp']*np.rad2deg(1)**2:6.3f}, "
              f"harmonic of cues {c['v_pred']*np.rad2deg(1)**2:6.3f} deg^2; summed/product - 1 = {c['loss']*100:+.2f}%")

    # (3) Cue conflict
    s1, s2 = -CONFLICT / 2, CONFLICT / 2
    print(f"\n3. Cue conflict s1 = {np.rad2deg(s1):+.1f}, s2 = {np.rad2deg(s2):+.1f} deg, b = 0")
    for g2 in G2S:
        sim = simulate_combination(g2, 0.0, rng, s1, s2)
        v1, v2 = sim["d1"][2].mean(), sim["d2"][2].mean()
        w_pred = (1 / v1) / (1 / v1 + 1 / v2)
        m3 = np.angle(np.mean(np.exp(1j * sim["d3"][0])))
        w_sim = (m3 - s2) / (s1 - s2)
        se = np.std(sim["d3"][0]) / np.sqrt(N_TRIALS) / CONFLICT
        res["conflict"].append(dict(g2=g2, w_pred=w_pred, w_sim=w_sim, se=se,
                                    w_gain=G1 / (G1 + g2), m3=m3))
        print(f"   g2 = {g2:4.1f}: combined mean {np.rad2deg(m3):+.3f} deg, w1 = {w_sim:.4f} "
              f"+- {se:.4f} vs reliability weight {w_pred:.4f} (gain ratio {G1/(G1+g2):.4f})")

    # (4) Cramer-Rao
    print(f"\n4. ML decoder vs Cramer-Rao bound, g = {CR_GAIN}, b = {CR_B}, {CR_TRIALS} trials")
    cr = []
    for n in CR_NS:
        R = simulate(S0, CR_GAIN, CR_B, CR_TRIALS, rng, n)
        sh = ml_estimate(R, CR_GAIN, CR_B, n)
        err = wrap(sh - S0)
        I = fisher(S0, CR_GAIN, CR_B, n)
        v = np.var(err)
        cr.append(dict(n=n, var=v, I=I, ratio=v * I, bias=np.mean(err),
                       se_ratio=v * I * np.sqrt(2 / (CR_TRIALS - 1)), spikes=R.sum(1).mean()))
        print(f"   N = {n:4d}: mean count {R.sum(1).mean():7.1f}, var(ML) {np.rad2deg(np.sqrt(v)):6.3f}^2 deg^2, "
              f"1/I_F {np.rad2deg(1/np.sqrt(I)):6.3f}^2 deg^2, var*I_F = {v*I:.4f} +- {cr[-1]['se_ratio']:.4f}, "
              f"bias {np.rad2deg(np.mean(err)):+.4f} deg")
    res["cr"] = cr

    # ---------------- assertions ----------------
    max_v = max(abs(c["err_v"]) for c in res["comb"])
    max_e = max(abs(c["err_e"]) for c in res["comb"])
    max_w = max(abs(c["w_sim"] - c["w_pred"]) for c in res["conflict"])
    cr_last = cr[-1]["ratio"] - 1
    res.update(max_v=max_v, max_e=max_e, max_w=max_w, cr_last=cr_last)
    print(f"\nSummary: combined posterior variance vs 1/(1/s1^2 + 1/s2^2): max |error| {max_v*100:.2f}% "
          f"(tolerance {COMB_TOL*100:.0f}%)")
    print(f"         combined estimate variance vs optimal: max |error| {max_e*100:.2f}%")
    print(f"         cue-conflict weight: max |w_sim - w_pred| {max_w:.4f} (tolerance {WEIGHT_TOL})")
    print(f"         ML variance x I_F at N = {CR_NS[-1]}: {cr[-1]['ratio']:.4f} (tolerance 1 +- {CR_TOL})")
    assert I_err < 1e-9, "dense Fisher closed form disagrees with exact sum"
    assert max_vm < VM_TOL, "grid posterior disagrees with von Mises closed form"
    assert max_prod < PROD_TOL, "summed code posterior is not the product of posteriors"
    assert max_v < COMB_TOL, f"combined posterior variance off by {max_v*100:.2f}%"
    assert max_e < COMB_TOL, f"combined estimate variance off by {max_e*100:.2f}%"
    assert max_w < WEIGHT_TOL, f"cue weights off by {max_w:.4f}"
    assert abs(cr_last) < CR_TOL, f"ML decoder not efficient at N = {CR_NS[-1]}: {cr[-1]['ratio']:.4f}"
    print("All probabilistic-population-code checks passed.")
    return res


# ---------------------------------------------------------------------------
# Figure
def plot(res):
    deg = np.rad2deg(1)
    fig, ax = plt.subplots(2, 3, figsize=(15, 9))
    s = np.linspace(-np.pi, np.pi, 721)

    a = ax[0, 0]
    F = tuning(s, G1, 0.0)
    for i in range(0, N, 10):
        a.plot(s * deg, F[:, i], color="0.6", lw=0.8)
    Fb = tuning(s, G1, B_VARIANT)
    a.plot(s * deg, Fb[:, N // 2], color="C3", lw=1.5, ls="--", label=f"b = {B_VARIANT} (variant)")
    a.plot(s * deg, F[:, N // 2], color="k", lw=1.5, label="b = 0")
    a.set(xlabel="stimulus s (deg)", ylabel="expected count", xlim=(-180, 180),
          title=f"Von Mises tuning, N = {N}, κ = {KAPPA}, gain g1 = {G1:g}\n(every 10th neuron)")
    a.legend(fontsize=8)

    a = ax[0, 1]
    ex = res["example"]
    p = preferred() * deg
    a.plot(p, ex["R1"], "o", ms=3, color="C0", label=f"r1 (g = {G1:g})")
    a.plot(p, ex["R2"], "s", ms=3, color="C1", label=f"r2 (g = {G1:g})", mfc="none")
    a.plot(p, ex["R3"], "^", ms=3, color="k", label="r3 = r1 + r2")
    a.set(xlabel="preferred stimulus (deg)", ylabel="spike count", xlim=(-180, 180),
          title="One trial, s = 0: two cues and their sum")
    a.legend(fontsize=8)

    a = ax[0, 2]
    L1 = log_post(ex["R1"][None], G1, 0)
    L2 = log_post(ex["R2"][None], G1, 0)
    L3 = log_post(ex["R3"][None], 2 * G1, 0)
    dens = lambda L: normalise(L)[0] / (2 * np.pi / N_GRID * deg)
    a.plot(GRID * deg, dens(L1), color="C0", label="p(s | r1)")
    a.plot(GRID * deg, dens(L2), color="C1", label="p(s | r2)")
    a.plot(GRID * deg, dens(L3), color="k", lw=2, label="p(s | r1 + r2)")
    a.plot(GRID * deg, dens(L1 + L2), color="w", lw=1, ls="--", label="p(s|r1) p(s|r2), normalised")
    a.set(xlabel="s (deg)", ylabel="posterior density (1/deg)", xlim=(-25, 25),
          title="Summing the codes multiplies the posteriors")
    a.legend(fontsize=8)

    a = ax[1, 0]
    k = deg**2
    vp = np.array([c["v_pred"] for c in res["comb"]]) * k
    a.loglog(vp, np.array([c["v3"] for c in res["comb"]]) * k, "o", color="k",
             label="posterior variance, b = 0")
    a.loglog(np.array([c["e_pred"] for c in res["comb"]]) * k,
             np.array([c["e3"] for c in res["comb"]]) * k, "s", mfc="none", color="C2",
             label="variance of estimate across trials, b = 0")
    a.loglog(np.array([c["v_pred"] for c in res["base"]]) * k,
             np.array([c["v3"] for c in res["base"]]) * k, "^", color="C3",
             label=f"posterior variance, b = {B_VARIANT}")
    lim = np.array([vp.min() * 0.7, max(c["v_pred"] for c in res["base"]) * k * 1.4])
    a.loglog(lim, lim, color="0.5", lw=1, zorder=0, label="identity")
    a.fill_between(lim, lim * (1 - COMB_TOL), lim * (1 + COMB_TOL), color="0.9", zorder=-1,
                   label="±5%")
    a.set(xlabel="predicted 1/(1/σ1² + 1/σ2²) (deg²)", ylabel="summed code (deg²)",
          title=f"Optimal combination, g2 = {', '.join(f'{g:g}' for g in G2S)}\n"
                f"max error {res['max_v']*100:.2f}% (posterior), {res['max_e']*100:.2f}% (estimate)")
    a.legend(fontsize=7)

    a = ax[1, 1]
    cf = res["conflict"]
    x = np.array([c["w_pred"] for c in cf])
    a.errorbar(x, [c["w_sim"] for c in cf], yerr=[2 * c["se"] for c in cf], fmt="o", color="k",
               label="combined estimate (±2 SE)")
    a.plot([0, 1], [0, 1], color="0.5", lw=1, label="reliability weight")
    a.plot(x, [c["w_gain"] for c in cf], "x", color="C3", label="g1/(g1 + g2)")
    a.set(xlabel="predicted weight of cue 1, σ1⁻²/(σ1⁻² + σ2⁻²)", ylabel="measured weight of cue 1",
          xlim=(0, 1), ylim=(0, 1),
          title=f"Cue conflict ({np.rad2deg(CONFLICT):g} deg): max |Δw| = {res['max_w']:.4f}")
    a.legend(fontsize=8)

    a = ax[1, 2]
    cr = res["cr"]
    n = np.array([c["n"] for c in cr])
    a.loglog(n, [c["var"] * k for c in cr], "o", color="k", label="var(ML estimate)")
    a.loglog(n, [k / c["I"] for c in cr], color="C0", label="Cramér–Rao 1/I_F")
    a.set(xlabel="neurons N", ylabel="variance (deg²)",
          title=f"ML decoder reaches the Cramér–Rao bound\n(g = {CR_GAIN:g}, b = {CR_B:g}; "
                f"var·I_F = {cr[-1]['ratio']:.3f} at N = {n[-1]})")
    a.legend(fontsize=8, loc="lower left")
    b = a.inset_axes([0.6, 0.55, 0.37, 0.3])
    b.errorbar(n, [c["ratio"] for c in cr], yerr=[2 * c["se_ratio"] for c in cr], fmt="o-", ms=3,
               color="k")
    b.axhline(1, color="C0", lw=1)
    b.set_xscale("log")
    b.set_ylabel("var·I_F", fontsize=7)
    b.tick_params(labelsize=7)

    fig.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "probabilistic_population_codes.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    t0 = _time.time()
    res = validate()
    plot(res)
    print(f"total runtime {_time.time() - t0:.1f} s")
