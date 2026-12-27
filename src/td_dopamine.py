"""Temporal-difference learning and dopamine prediction errors
(Schultz, Dayan & Montague 1997).

Model. A trial is T = 50 time bins of DT = 100 ms. A conditioned stimulus
(CS) appears at bin t_CS = 10 (1.0 s) and a unit reward r = 1 is delivered
at bin t_R = 30 (3.0 s), D = t_R - t_CS = 20 bins (2.0 s) later. The
stimulus is represented by a complete serial compound (tapped delay line;
Montague, Dayan & Sejnowski 1996): feature i is 1 at bin t = t_CS + i and 0
otherwise, i = 0 ... T - 1 - t_CS, so before the CS every feature is 0. The
value is linear in the features, V(t) = sum_i w_i x_i(t), and estimates the
discounted sum of future rewards,

    V(t) ~ E[ sum_{k >= 1} gamma^(k-1) r(t + k) ].

The prediction error on the transition into bin t, the quantity that
Schultz et al. identify with the phasic dopamine response, is

    delta(t) = r(t) + gamma V(t) - V(t - 1),

and the weights are updated online (TD(0), Sutton 1988) at every bin:

    w <- w + alpha delta(t) x(t - 1).

A terminal transition into bin T with V(T) = 0 closes each trial.
Parameters (chosen here; the paper was not re-read for this implementation,
and its figures use a similar delay line with gamma close to 1):
gamma = 0.98, alpha = 0.1, 500 training trials, then one probe trial with
the reward omitted.

Integrator. None: the model is a discrete-time map, one update per 100 ms
bin, evaluated exactly in floating point.

Closed forms used for validation.
(a) Fixed point. With m = t_R - 1 - t bins left before the reward, the
    discounted return from bin t is V*(t) = gamma^m for t_CS <= t < t_R and
    0 elsewhere; hence at convergence delta(t_CS) = gamma^D at the CS,
    delta(t_R) = 0 at the reward, and delta(t_R) = -1 if it is omitted.
(b) LSTD. The TD fixed point is also the solution of the linear system
    A w = b, A = sum_t x(t-1) (x(t-1) - gamma x(t))^T,
    b = sum_t x(t-1) r(t), solved directly with numpy.linalg.solve.
(c) Learning curve. Within a trial w_{t-1} is updated before w_t, so it
    sees the previous trial's w_t, and the weight m bins before the reward
    obeys w_m^(k+1) = (1 - alpha) w_m^k + alpha gamma w_(m-1)^k (with
    w_(-1) replaced by the reward, 1/gamma). Starting from w = 0 the exact
    solution is

        w_m^k = gamma^m P(Bin(k, alpha) > m),

    so on trial k (k earlier trials) the prediction error at the reward is
    (1 - alpha)^k and at the CS is gamma^D P(Bin(k, alpha) >= D): the error
    "moves" from the reward to the CS, and the CS response cannot appear
    before trial D + 1.
(d) Partial reinforcement. If the reward is given with probability p the
    update is still linear in r, so the expected weights are p times (c):
    the time-averaged V(t_CS) after learning should be p gamma^(D-1), and the
    error at the reward should be +(1 - p) on rewarded and -p on omitted
    trials on average (Fiorillo, Tobler & Schultz 2003).

Validation:
(1) Roadmap: V after 500 trials vs V* (max error < 1e-3); the LSTD solution
    vs V* (< 1e-12).
(2) The simulated delta(t) on every bin of every trial and the weights after
    every trial vs the binomial closed form (c) (< 1e-12).
(3) Roadmap: transfer and dip. delta at the reward goes from 1 to < 1e-3,
    delta at the CS from 0 to gamma^D (within 1e-3), with first nonzero CS
    response on trial D + 1; delta at the omitted reward = -1 (within 1e-3)
    and no error elsewhere on the probe trial except at the CS.
(4) Partial reinforcement p = 0.5, alpha = 0.05, 20,000 trials: mean V(t_CS)
    over trials 2,000-20,000 vs p gamma^(D-1) (tolerance 2%; batch-means SE
    printed).

RNG: NumPy PCG64 seeded with SEED (printed); used only for partial
reinforcement.
"""

from pathlib import Path
import time as _time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats                   # validation only (binomial survival function)

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "figures"

# ---------------------------------------------------------------------------
# Parameters
SEED = 1997
DT = 0.1                 # s per time bin
T = 50                   # bins per trial
T_CS = 10                # CS onset bin
T_R = 30                 # reward bin
D = T_R - T_CS           # CS-reward delay in bins
GAMMA = 0.98
ALPHA = 0.1
N_TRIALS = 500
N_FEAT = T - T_CS        # complete serial compound features
P_PARTIAL = 0.5
ALPHA_PARTIAL = 0.05
N_PARTIAL = 20_000
BURN_PARTIAL = 2_000

# Tolerances
V_TOL = 1e-3             # roadmap: converged values vs discounted return
EXACT_TOL = 1e-12        # learning curve and LSTD vs closed forms
TRANSFER_TOL = 1e-3      # CS/reward/omission errors at convergence
PARTIAL_TOL = 0.02       # relative, partial-reinforcement mean value


# ---------------------------------------------------------------------------
# Model
def features(t):
    """Complete serial compound: one-hot feature index active at bin t, or -1."""
    i = t - T_CS
    return i if 0 <= i < N_FEAT else -1


def value(w, t):
    i = features(t)
    return w[i] if i >= 0 else 0.0


def run_trial(w, alpha, rewarded=True, learn=True):
    """One trial of online TD(0). Modifies w in place; returns delta(t), t = 0..T-1
    (delta(0) = 0 by definition) and V(t)."""
    delta = np.zeros(T)
    V = np.array([value(w, t) for t in range(T)])
    for t in range(1, T + 1):             # t = T is the terminal transition
        r = 1.0 if (rewarded and t == T_R) else 0.0
        v_now = value(w, t) if t < T else 0.0
        v_prev = value(w, t - 1)
        d = r + GAMMA * v_now - v_prev
        if t < T:
            delta[t] = d
        i = features(t - 1)
        if learn and i >= 0:
            w[i] += alpha * d
    return delta, V


def simulate(n_trials=N_TRIALS, alpha=ALPHA):
    w = np.zeros(N_FEAT)
    deltas = np.zeros((n_trials, T))
    weights = np.zeros((n_trials + 1, N_FEAT))
    for k in range(n_trials):
        deltas[k], _ = run_trial(w, alpha)
        weights[k + 1] = w
    probe, V_probe = run_trial(w.copy(), alpha, rewarded=False, learn=False)
    return dict(deltas=deltas, weights=weights, w=w, probe=probe, V=V_probe)


def simulate_partial(rng, p=P_PARTIAL, alpha=ALPHA_PARTIAL, n_trials=N_PARTIAL):
    w = np.zeros(N_FEAT)
    v_cs = np.zeros(n_trials)
    d_rew = np.zeros(n_trials)
    rewarded = rng.random(n_trials) < p
    for k in range(n_trials):
        d, _ = run_trial(w, alpha, rewarded=rewarded[k])
        v_cs[k] = w[0]
        d_rew[k] = d[T_R]
    return dict(v_cs=v_cs, d_rew=d_rew, rewarded=rewarded)


# ---------------------------------------------------------------------------
# Closed forms (validation)
def v_star():
    V = np.zeros(T)
    t = np.arange(T_CS, T_R)
    V[t] = GAMMA ** (T_R - 1 - t)
    return V


def lstd():
    A = np.zeros((N_FEAT, N_FEAT))
    b = np.zeros(N_FEAT)
    for t in range(1, T + 1):
        i = features(t - 1)
        if i < 0:
            continue
        x_prev = np.zeros(N_FEAT); x_prev[i] = 1.0
        x_now = np.zeros(N_FEAT)
        j = features(t) if t < T else -1
        if j >= 0:
            x_now[j] = 1.0
        A += np.outer(x_prev, x_prev - GAMMA * x_now)
        b += x_prev * (1.0 if t == T_R else 0.0)
    return np.linalg.solve(A, b)


def w_closed(k, alpha=ALPHA, scale=1.0):
    """Weights after k trials: w_m = gamma^m P(Bin(k, alpha) > m), m = t_R - 1 - t."""
    w = np.zeros(N_FEAT)
    i = np.arange(D)                      # features for t_CS <= t < t_R
    m = D - 1 - i
    w[i] = scale * GAMMA ** m * stats.binom.sf(m, k, alpha)
    return w


def delta_closed(k, alpha=ALPHA, rewarded=True):
    w = w_closed(k, alpha)
    d = np.zeros(T)
    for t in range(1, T):
        r = 1.0 if (rewarded and t == T_R) else 0.0
        vi = features(t); vp = features(t - 1)
        d[t] = r + GAMMA * (w[vi] if vi >= 0 else 0.0) - (w[vp] if vp >= 0 else 0.0)
    return d


def batch_se(x, n_batches=20):
    b = np.array_split(x, n_batches)
    m = np.array([bb.mean() for bb in b])
    return m.std(ddof=1) / np.sqrt(n_batches)


# ---------------------------------------------------------------------------
# Validation
def validate():
    t0 = _time.time()
    print(f"Seed {SEED}; T = {T} bins of {DT*1e3:.0f} ms, CS at bin {T_CS}, reward at bin {T_R} "
          f"(D = {D}), gamma = {GAMMA}, alpha = {ALPHA}, {N_TRIALS} trials")
    sim = simulate()
    Vs = v_star()

    # (1) converged values
    err_V = np.max(np.abs(sim["V"] - Vs))
    w_ls = lstd()
    V_ls = np.array([value(w_ls, t) for t in range(T)])
    err_ls = np.max(np.abs(V_ls - Vs))
    print("\n1. Values after learning vs discounted return gamma^(t_R - 1 - t)")
    print(f"   V(t_CS) = {sim['V'][T_CS]:.10f} vs {Vs[T_CS]:.10f}; V(t_R - 1) = "
          f"{sim['V'][T_R-1]:.10f} vs 1")
    print(f"   max |V - V*| over the trial = {err_V:.2e} (tolerance {V_TOL:g})")
    print(f"   LSTD solution of A w = b: max |V_LSTD - V*| = {err_ls:.2e} (tolerance {EXACT_TOL:g})")
    # trials needed for max error < V_TOL according to the closed form
    k_conv = next(k for k in range(1, 5000)
                  if np.max(np.abs(w_closed(k) - w_closed(10**6))) < V_TOL)
    print(f"   closed form: max error first < {V_TOL:g} after {k_conv} trials")

    # (2) entire learning curve vs binomial closed form
    err_w = max(np.max(np.abs(sim["weights"][k] - w_closed(k))) for k in range(N_TRIALS + 1))
    err_d = max(np.max(np.abs(sim["deltas"][k] - delta_closed(k))) for k in range(N_TRIALS))
    print("\n2. Learning curve vs w_m^k = gamma^m P(Bin(k, alpha) > m)")
    print(f"   weights after every trial: max |diff| = {err_w:.2e}")
    print(f"   delta(t) on every bin of every trial: max |diff| = {err_d:.2e} (tolerance {EXACT_TOL:g})")

    # (3) transfer and omission dip
    d_cs = sim["deltas"][:, T_CS]
    d_r = sim["deltas"][:, T_R]
    first_cs = int(np.argmax(d_cs > 0)) + 1          # 1-based trial number
    k_half_cs = int(np.argmax(d_cs > d_r)) + 1
    probe = sim["probe"]
    other = np.delete(probe, [T_CS, T_R])
    print("\n3. Transfer of the prediction error from reward to CS")
    print(f"   trial 1: delta(CS) = {d_cs[0]:.4f}, delta(reward) = {d_r[0]:.4f}")
    print(f"   trial {N_TRIALS}: delta(CS) = {d_cs[-1]:.6f} (gamma^D = {GAMMA**D:.6f}), "
          f"delta(reward) = {d_r[-1]:.2e}")
    print(f"   first nonzero CS response on trial {first_cs} (closed form D + 1 = {D+1}); "
          f"CS response exceeds reward response from trial {k_half_cs}")
    print(f"   omission probe: delta(t_R) = {probe[T_R]:.6f} (closed form -1), "
          f"delta(CS) = {probe[T_CS]:.6f}, max |delta| elsewhere = {np.max(np.abs(other)):.1e}")

    # (4) partial reinforcement
    rng = np.random.Generator(np.random.PCG64(SEED))
    part = simulate_partial(rng)
    v = part["v_cs"][BURN_PARTIAL:]
    pred = P_PARTIAL * GAMMA ** (D - 1)
    se = batch_se(v)
    rel_p = v.mean() / pred - 1
    rw = part["rewarded"][BURN_PARTIAL:]
    dr = part["d_rew"][BURN_PARTIAL:]
    print(f"\n4. Partial reinforcement p = {P_PARTIAL}, alpha = {ALPHA_PARTIAL}, {N_PARTIAL} trials")
    print(f"   mean V(t_CS), trials {BURN_PARTIAL}-{N_PARTIAL}: {v.mean():.5f} +- {se:.5f} "
          f"vs p gamma^(D-1) = {pred:.5f} ({rel_p*100:+.2f}%, tolerance {PARTIAL_TOL*100:.0f}%)")
    print(f"   SD of V(t_CS) across trials {v.std():.4f}")
    print(f"   delta at reward: rewarded {dr[rw].mean():+.4f} (1 - p = "
          f"{1-P_PARTIAL:+.4f}), omitted {dr[~rw].mean():+.4f} ({-P_PARTIAL:+.4f})")

    print(f"\nSummary: max |V - V*| = {err_V:.2e}; learning curve vs binomial closed form "
          f"{max(err_w, err_d):.1e}; delta(CS) = {d_cs[-1]:.5f} vs {GAMMA**D:.5f}; "
          f"omission dip {probe[T_R]:.5f}; partial reinforcement {rel_p*100:+.2f}%")
    print(f"Runtime {(_time.time()-t0):.1f} s")

    assert err_V < V_TOL, f"converged values off by {err_V:.2e}"
    assert err_ls < EXACT_TOL, "LSTD fixed point disagrees with discounted return"
    assert err_w < EXACT_TOL and err_d < EXACT_TOL, "learning curve disagrees with binomial closed form"
    assert d_r[0] == 1.0 and d_cs[0] == 0.0, "first trial should have error at reward only"
    assert abs(d_r[-1]) < TRANSFER_TOL, "error at reward did not vanish"
    assert abs(d_cs[-1] - GAMMA ** D) < TRANSFER_TOL, "error at CS not gamma^D"
    assert first_cs == D + 1, f"CS response appeared on trial {first_cs}, expected {D+1}"
    assert abs(probe[T_R] + 1.0) < TRANSFER_TOL, "omission dip not -1"
    assert np.max(np.abs(other)) < TRANSFER_TOL, "probe trial has errors away from CS and reward"
    assert abs(rel_p) < PARTIAL_TOL, f"partial reinforcement value off by {rel_p*100:.2f}%"
    print("All TD / dopamine checks passed.")
    return dict(sim=sim, Vs=Vs, V_ls=V_ls, part=part, pred=pred, d_cs=d_cs, d_r=d_r,
                err_V=err_V, err_w=err_w, err_d=err_d)


# ---------------------------------------------------------------------------
# Figure
def plot(res):
    sim = res["sim"]
    tt = np.arange(T) * DT
    ks = np.arange(1, N_TRIALS + 1)
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))

    a = ax[0, 0]
    for k, c in [(0, "C0"), (D, "C1"), (60, "C2"), (N_TRIALS - 1, "k")]:
        a.step(tt, sim["deltas"][k], where="mid", color=c, label=f"trial {k+1}")
    a.step(tt, sim["probe"], where="mid", color="C3", ls="--", label="probe, reward omitted")
    for x, lab in [(T_CS, "CS"), (T_R, "reward")]:
        a.axvline(x * DT, color="0.7", lw=0.8)
        a.text(x * DT, 1.05, lab, ha="center", fontsize=8)
    a.set(xlabel="time in trial (s)", ylabel="prediction error δ(t)",
          title="Dopamine-like error: reward → CS, dip at omission", ylim=(-1.15, 1.15))
    a.legend(fontsize=7, loc="lower left")

    a = ax[0, 1]
    im = a.imshow(sim["deltas"][:150], aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1,
                  extent=[-DT / 2, (T - 0.5) * DT, 150.5, 0.5])
    a.set(xlabel="time in trial (s)", ylabel="trial", title="δ(t) over the first 150 trials")
    fig.colorbar(im, ax=a, fraction=0.046)

    a = ax[0, 2]
    kk = np.arange(N_TRIALS)
    a.plot(ks, res["d_cs"], ".", ms=3, color="C0", label="δ at CS (simulation)")
    a.plot(ks, GAMMA ** D * stats.binom.sf(D - 1, kk, ALPHA), color="C0", lw=1,
           label="γ^D P(Bin(k, α) ≥ D)")
    a.plot(ks, res["d_r"], ".", ms=3, color="C3", label="δ at reward (simulation)")
    a.plot(ks, (1 - ALPHA) ** kk, color="C3", lw=1, label="(1 − α)^k")
    a.set(xscale="log", xlabel="trial", ylabel="δ", title="Transfer of the error vs closed form")
    a.legend(fontsize=7)

    a = ax[1, 0]
    a.plot(tt, res["Vs"], "k-", lw=3, alpha=0.3, label="discounted return γ^(t_R−1−t)")
    a.step(tt, sim["V"], where="mid", color="C0", label=f"V after {N_TRIALS} trials")
    a.plot(tt, res["V_ls"], "x", color="C1", ms=4, label="LSTD fixed point")
    a.set(xlabel="time in trial (s)", ylabel="V(t)",
          title=f"Learned value, max error {res['err_V']:.1e}")
    a.legend(fontsize=7)

    a = ax[1, 1]
    for m, c in zip([0, 5, 10, 15, 19], ["C0", "C1", "C2", "C4", "C3"]):
        i = D - 1 - m
        a.plot(np.arange(N_TRIALS + 1), sim["weights"][:, i], ".", ms=2, color=c)
        a.plot(np.arange(N_TRIALS + 1), GAMMA ** m * stats.binom.sf(m, np.arange(N_TRIALS + 1), ALPHA),
               color=c, lw=1, label=f"m = {m} bins before reward")
    a.set(xlim=(0, 400), xlabel="trials completed k", ylabel="weight w_m",
          title=f"Weights (dots) vs γ^m P(Bin(k,α) > m), max diff {max(res['err_w'], res['err_d']):.0e}")
    a.legend(fontsize=7)

    a = ax[1, 2]
    v = res["part"]["v_cs"]
    a.plot(np.arange(1, N_PARTIAL + 1), v, lw=0.4, color="C0", label="V(t_CS), p = 0.5")
    a.axhline(res["pred"], color="k", ls="--", label="p γ^(D−1)")
    kk = np.arange(N_PARTIAL + 1)
    a.plot(kk[:3000], P_PARTIAL * GAMMA ** (D - 1) * stats.binom.sf(D - 1, kk[:3000], ALPHA_PARTIAL),
           color="C1", label="expected learning curve")
    a.axvspan(BURN_PARTIAL, N_PARTIAL, color="0.9", zorder=-1)
    a.set(xscale="log", xlabel="trial", ylabel="V(t_CS)",
          title=f"Partial reinforcement: mean {v[BURN_PARTIAL:].mean():.4f} vs {res['pred']:.4f}")
    a.legend(fontsize=7)

    fig.suptitle("TD(0) with a complete serial compound (Schultz, Dayan & Montague 1997)")
    fig.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    out = FIGURES / "td_dopamine.png"
    fig.savefig(out, dpi=150)
    print(f"Figure written to {out}")


if __name__ == "__main__":
    res = validate()
    plot(res)
