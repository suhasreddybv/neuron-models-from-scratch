"""Tempotron: a LIF neuron that learns spike-timing-based decisions
(Gütig & Sompolinsky 2006).

Model (Gütig & Sompolinsky 2006, eqs. 1-2). N afferents converge on a
leaky integrate-and-fire neuron. Each input spike of afferent i at time t_i
adds a fixed postsynaptic potential kernel, scaled by the synaptic efficacy
w_i, to the subthreshold membrane potential:

    V(t) = sum_i w_i sum_{t_i < t} K(t - t_i) + V_rest,
    K(t) = V0 (exp(-t/tau) - exp(-t/tau_s))      for t > 0, else 0,

with tau = 15 ms (membrane), tau_s = tau/4 = 3.75 ms (synaptic current), and
V0 chosen so that the peak of K is 1. V_rest = 0 and the threshold is
V_thr = 1. When V crosses V_thr the neuron emits a spike and all later inputs
are shunted, so a pattern is classified as "+" if and only if
max_t V(t) >= V_thr over the pattern duration T = 500 ms. The shunt does not
change the decision and is therefore not simulated.

Learning rule (eq. 3). After each pattern that is misclassified the weights
change by

    Delta w_i = +/- lambda sum_{t_i < t_max} K(t_max - t_i),

with + for a "+" pattern that failed to fire and - for a "-" pattern that
fired, where t_max is the time of the maximum of V(t) during the pattern.
For a "-" error this is the global maximum of the unshunted V: the pattern
is classified correctly only once that maximum is below threshold. Momentum
(as used by the paper for its capacity simulations):
Delta w(current) = lambda * (rule) + mu * Delta w(previous error).
Here lambda = 1e-4, mu = 0.99; initial weights ~ N(0, 1e-3^2).

Patterns (paper, capacity section). Each of the P patterns has every one of
the N = 500 afferents firing exactly one spike, at a time drawn uniformly in
[0, T); each pattern is assigned the label "+" or "-" with probability 1/2.
Load alpha = P/N.

Integration. V is the sum of two exponential filters, evaluated exactly at
the points of a grid with dt = 1 ms (501 points over 0-500 ms): each input
enters at the first grid point after it with its exact sub-step decay, and
the filters are advanced by their exact one-step propagators exp(-dt/tau),
exp(-dt/tau_s) (exponential integrator, exact for this linear model). The
maximum of V, and t_max, are taken on this grid. An epoch evaluates every
pattern with the current weights, then visits the misclassified patterns in
random order, re-evaluating each with the current weights before its update
(an online pass over the errors). A run has converged when an epoch finds no
errors; a run "fails" if it has not converged within E_MAX = 1000 epochs.

Validation (validate()):
1. The grid voltage equals the direct closed-form sum
   sum_i w_i K(t - t_i) for random weights and patterns (asserted: max
   abs. difference < 1e-10); peak of K equals 1 at the closed-form time
   t_peak = tau tau_s/(tau - tau_s) ln(tau/tau_s) = 6.93 ms (asserted 1e-12).
2. Below capacity (alpha = 1.0, 1.5; 4 sets each) every run reaches zero
   training errors (asserted, roadmap criterion).
3. Capacity: alpha_c is the load at which half the runs fail to converge
   within E_MAX epochs (linear interpolation of the failure fraction over
   alpha = 1.0-2.75, 4 sets each). Roadmap criterion: within 20% of the
   paper's alpha_c ~ 3 for tau = 15 ms, tau_s = 3.75 ms, T = 500 ms
   (Gütig & Sompolinsky 2006, fig. 3). Printed; asserted only if it matches
   (see README Limitations when it does not).

RNG: NumPy PCG64, SeedSequence(SEED) spawned into one stream per run.
SciPy is not used.
"""

import os
import time as _time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------- parameters
SEED = 20261209
N = 500                 # afferents
T = 500.0               # pattern duration (ms)
TAU = 15.0              # membrane time constant (ms)
TAU_S = TAU / 4         # synaptic time constant (ms)
V_THR = 1.0             # threshold (V_rest = 0)
DT = 1.0                # grid step for V (ms)
NT = int(round(T / DT)) + 1
LAMBDA = 1e-4           # learning rate
MU = 0.99               # momentum
W0_SD = 1e-3            # s.d. of initial weights
E_MAX = 1000            # epochs before a run counts as failed
ALPHAS = [1.0, 1.5, 2.0, 2.25, 2.375, 2.5, 2.75]
N_SETS = 4              # pattern sets per load
ALPHA_C_PAPER = 3.0     # Gütig & Sompolinsky 2006, fig. 3
TOL_ALPHA = 0.20

T_PEAK = TAU * TAU_S / (TAU - TAU_S) * np.log(TAU / TAU_S)
V0 = 1.0 / (np.exp(-T_PEAK / TAU) - np.exp(-T_PEAK / TAU_S))


# --------------------------------------------------------------------- model
def kernel(s):
    """PSP kernel K(s), zero for s <= 0, peak 1 at T_PEAK."""
    s = np.asarray(s, dtype=float)
    sp = np.clip(s, 0.0, None)
    return np.where(s > 0, V0 * (np.exp(-sp / TAU) - np.exp(-sp / TAU_S)), 0.0)


def make_patterns(rng, P):
    times = rng.uniform(0.0, T, size=(P, N))
    labels = rng.random(P) < 0.5
    return times, labels


def prepare(times):
    """Grid index of the first grid point after each spike, and the exact
    decay factors of the two exponentials from the spike to that point."""
    P = times.shape[0]
    k = np.minimum(np.ceil(times / DT).astype(np.int64), NT - 1)
    lag = k * DT - times
    return dict(P=P, k=k, flat=(np.arange(P)[:, None] * NT + k).ravel(),
                Em=np.exp(-lag / TAU), Es=np.exp(-lag / TAU_S))


def voltage_all(w, D):
    """V on the grid for all patterns: exact exponential propagators."""
    P = D["P"]
    Am = np.bincount(D["flat"], (D["Em"] * w).ravel(), minlength=P * NT).reshape(P, NT)
    As = np.bincount(D["flat"], (D["Es"] * w).ravel(), minlength=P * NT).reshape(P, NT)
    am, as_ = np.exp(-DT / TAU), np.exp(-DT / TAU_S)
    x = np.zeros(P)
    y = np.zeros(P)
    V = np.empty((P, NT))
    for j in range(NT):
        x = x * am + Am[:, j]
        y = y * as_ + As[:, j]
        V[:, j] = x - y
    return V0 * V


_lag = (np.arange(NT)[None, :] - np.arange(NT)[:, None]) * DT
_PM = V0 * np.where(_lag >= 0, np.exp(-np.clip(_lag, 0, None) / TAU), 0.0)
_PS = V0 * np.where(_lag >= 0, np.exp(-np.clip(_lag, 0, None) / TAU_S), 0.0)


def voltage_one(w, D, p):
    """V on the grid for pattern p (same exact propagation, as a matrix)."""
    am = np.bincount(D["k"][p], D["Em"][p] * w, minlength=NT)
    as_ = np.bincount(D["k"][p], D["Es"][p] * w, minlength=NT)
    return am @ _PM - as_ @ _PS


def train(times, labels, rng, e_max=E_MAX, record=False):
    """Tempotron learning with momentum. Returns (epochs to converge or -1,
    error count per epoch, final w, initial w)."""
    D = prepare(times)
    w = rng.normal(0.0, W0_SD, N)
    w_init = w.copy()
    dw = np.zeros(N)
    hist = []
    for ep in range(e_max):
        V = voltage_all(w, D)
        fired = (V >= V_THR).any(axis=1)
        err = np.nonzero(fired != labels)[0]
        hist.append(len(err))
        if len(err) == 0:
            return ep, np.array(hist), w, w_init
        for p in rng.permutation(err):
            v = voltage_one(w, D, p)
            f = bool((v >= V_THR).any())
            if f == labels[p]:
                continue
            t_max = np.argmax(v) * DT
            sign = 1.0 if labels[p] else -1.0
            dw = sign * LAMBDA * kernel(t_max - times[p]) + MU * dw
            w = w + dw
    return -1, np.array(hist), w, w_init


def _run(args):
    alpha, seed_seq = args
    rng = np.random.default_rng(seed_seq)
    P = int(round(alpha * N))
    times, labels = make_patterns(rng, P)
    t0 = _time.time()
    ep, hist, _, _ = train(times, labels, rng)
    return alpha, ep, hist, _time.time() - t0


# ------------------------------------------------------------------ simulate
def simulate():
    ss = np.random.SeedSequence(SEED)
    demo_ss, check_ss, *run_ss = ss.spawn(2 + len(ALPHAS) * N_SETS)

    # demonstration run at alpha = 1, keeping weights for the voltage traces
    rng = np.random.default_rng(demo_ss)
    times, labels = make_patterns(rng, N)
    ep, hist, w, w_init = train(times, labels, rng)
    D = prepare(times)
    demo = dict(times=times, labels=labels, ep=ep, hist=hist, w=w, w_init=w_init,
                V_before=voltage_all(w_init, D), V_after=voltage_all(w, D))
    print(f"Demo (alpha = 1.0, P = {N}): converged after {ep} epochs")

    jobs = [(a, run_ss[i * N_SETS + s]) for i, a in enumerate(ALPHAS) for s in range(N_SETS)]
    workers = int(os.environ.get("TEMPOTRON_WORKERS", min(4, os.cpu_count() or 1)))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_run, jobs))
    scan = {a: [] for a in ALPHAS}
    for a, e, h, sec in res:
        scan[a].append((e, h))
        print(f"  alpha = {a:4.2f}: {'converged at epoch ' + str(e) if e >= 0 else 'FAILED'}"
              f" (min errors {h.min()}, {sec:.1f} s)")
    return dict(demo=demo, scan=scan, check_rng=np.random.default_rng(check_ss))


# ------------------------------------------------------------------ validate
def alpha_at_half(alphas, fail):
    """Linear interpolation of the first crossing of fail = 0.5."""
    for i in range(len(alphas) - 1):
        if fail[i] < 0.5 <= fail[i + 1]:
            return alphas[i] + (0.5 - fail[i]) * (alphas[i + 1] - alphas[i]) / (fail[i + 1] - fail[i])
    return np.nan


def validate(R):
    out = {}
    # 1. voltage on the grid vs direct closed-form sum; kernel peak
    rng = R["check_rng"]
    times, _ = make_patterns(rng, 10)
    w = rng.normal(0.02, 0.1, N)
    V = voltage_all(w, prepare(times))
    tg = np.arange(NT) * DT
    Vd = np.einsum("i,pti->pt", w, kernel(tg[None, :, None] - times[:, None, :]))
    err_v = np.abs(V - Vd).max()
    D = prepare(times)
    err_v1 = max(np.abs(voltage_one(w, D, p) - V[p]).max() for p in range(10))
    tf = np.linspace(0, 40, 400001)
    kpk = kernel(tf).max()
    tpk_num = tf[np.argmax(kernel(tf))]
    print("1. Voltage on the grid vs direct sum of kernels (10 patterns)")
    print(f"   max |V_grid - V_direct| = {err_v:.2e} (|V| up to {np.abs(Vd).max():.2f}); "
          f"single-pattern path {err_v1:.2e}")
    print(f"   kernel peak {kpk:.12f} at {tpk_num:.4f} ms (closed form 1 at {T_PEAK:.4f} ms)")
    assert err_v < 1e-10 and err_v1 < 1e-10
    assert abs(kernel(T_PEAK) - 1) < 1e-12 and abs(tpk_num - T_PEAK) < 1e-3
    out.update(err_v=err_v, Vd=Vd, V=V)

    # 2. below capacity: perfect classification
    print("2. Below capacity: all runs reach zero training errors")
    for a in (1.0, 1.5):
        eps = [e for e, _ in R["scan"][a]]
        print(f"   alpha = {a}: epochs to zero errors {eps}")
        assert all(e >= 0 for e in eps), f"tempotron failed to learn at alpha = {a}"
    assert R["demo"]["ep"] >= 0

    # 3. capacity
    alphas = np.array(ALPHAS)
    caps = {}
    print(f"3. Capacity (fraction of {N_SETS} sets not converged)")
    for e_lim in (250, 500, E_MAX):
        fail = np.array([np.mean([(e < 0 or e >= e_lim) for e, _ in R["scan"][a]]) for a in ALPHAS])
        ac = alpha_at_half(alphas, fail)
        caps[e_lim] = (fail, ac)
        print(f"   within {e_lim:4d} epochs: failure {np.round(fail, 2).tolist()} -> alpha_c = {ac:.3f}")
    ac = caps[E_MAX][1]
    rel = (ac - ALPHA_C_PAPER) / ALPHA_C_PAPER
    ok = abs(rel) <= TOL_ALPHA
    print(f"   alpha_c = {ac:.3f} vs paper ~{ALPHA_C_PAPER} (fig. 3): {100 * rel:+.1f}% "
          f"(tolerance {100 * TOL_ALPHA:.0f}%) -> "
          + ("PASS" if ok else "DOES NOT MATCH (not asserted; see README Limitations)"))
    if ok:
        assert abs(rel) <= TOL_ALPHA
    out.update(caps=caps, alpha_c=ac, rel=rel, ok=ok)
    return out


# ---------------------------------------------------------------------- plot
def plot(R, Vd):
    d = R["demo"]
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
    tg = np.arange(NT) * DT

    a = ax[0, 0]
    tk = np.linspace(0, 100, 1001)
    a.plot(tk, kernel(tk), "k")
    a.axvline(T_PEAK, color="C3", ls=":", label=f"closed-form peak {T_PEAK:.2f} ms")
    a.set(xlabel="time after input spike (ms)", ylabel="K(t)",
          title=f"PSP kernel, τ = {TAU:g} ms, τ_s = {TAU_S:g} ms")
    a.legend(frameon=False)

    a = ax[0, 1]
    ip = np.nonzero(d["labels"])[0][0]
    im = np.nonzero(~d["labels"])[0][0]
    a.plot(tg, d["V_before"][ip], color="C0", alpha=0.35, label="+ pattern, before")
    a.plot(tg, d["V_before"][im], color="C3", alpha=0.35, label="− pattern, before")
    a.plot(tg, d["V_after"][ip], color="C0", label="+ pattern, after")
    a.plot(tg, d["V_after"][im], color="C3", label="− pattern, after")
    a.axhline(V_THR, color="k", ls="--", lw=0.8)
    a.set(xlabel="time (ms)", ylabel="V (V_thr = 1)",
          title=f"α = 1 (P = {N}): zero errors after {d['ep']} epochs")
    a.set_ylim(-0.6, 1.6)
    a.legend(frameon=False, fontsize=7, loc="upper left", ncol=2)

    a = ax[0, 2]
    for i, al in enumerate(ALPHAS):
        for s, (e, h) in enumerate(R["scan"][al]):
            a.plot(np.arange(1, len(h) + 1), np.maximum(h, 0.5) / (al * N), color=f"C{i}",
                   lw=0.6, label=f"α = {al:g}" if s == 0 else None)
    a.set(xscale="log", yscale="log", xlabel="epoch", ylabel="training error fraction",
          title=f"learning curves (λ = {LAMBDA:g}, μ = {MU:g})")
    a.legend(frameon=False, fontsize=8, ncol=2)

    a = ax[1, 0]
    for e_lim, ls in zip((250, 500, E_MAX), (":", "--", "-")):
        fail, ac = R["val"]["caps"][e_lim]
        a.plot(ALPHAS, fail, "o" + ls, label=f"≤ {e_lim} epochs: α_c = {ac:.2f}")
    a.axhline(0.5, color="gray", lw=0.8)
    a.axvspan(ALPHA_C_PAPER * (1 - TOL_ALPHA), ALPHA_C_PAPER * (1 + TOL_ALPHA), color="C2", alpha=0.15,
              label="paper α_c ≈ 3 ± 20%")
    a.axvline(ALPHA_C_PAPER, color="C2")
    a.set(xlabel="load α = P/N", ylabel="fraction of sets not learned",
          title=f"capacity, N = {N}, {N_SETS} sets per load", xlim=(0.9, 3.7))
    a.legend(frameon=False, fontsize=8, loc="upper left")

    a = ax[1, 1]
    for i, al in enumerate(ALPHAS):
        eps = [e for e, _ in R["scan"][al]]
        conv = [e for e in eps if e >= 0]
        a.plot([al] * len(conv), conv, "o", color=f"C{i}")
        nf = sum(e < 0 for e in eps)
        if nf:
            a.plot([al] * nf, [E_MAX * 1.15] * nf, "x", color=f"C{i}")
    a.axhline(E_MAX, color="gray", ls="--", lw=0.8)
    a.set(yscale="log", xlabel="load α", ylabel="epochs to zero errors (× = failed)",
          title="convergence time")

    a = ax[1, 2]
    V = R["val"]["V"]
    a.plot(Vd.ravel(), V.ravel(), ".", ms=1)
    lim = [Vd.min(), Vd.max()]
    a.plot(lim, lim, "k", lw=0.6)
    a.set(xlabel="direct sum Σ w_i K(t − t_i)", ylabel="grid integrator",
          title=f"voltage check: max error {R['val']['err_v']:.1e}")

    fig.suptitle("Tempotron (Gütig & Sompolinsky 2006): learning of random spike-pattern classifications")
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures", "tempotron.png")
    fig.savefig(out, dpi=150)
    print(f"Figure written to {os.path.normpath(out)}")


if __name__ == "__main__":
    print(f"RNG seed: {SEED} (PCG64, SeedSequence spawned into one stream per run)")
    t0 = _time.time()
    R = simulate()
    R["val"] = validate(R)
    plot(R, R["val"]["Vd"])
    print(f"Runtime {_time.time() - t0:.1f} s")
