"""Perceptron capacity of a sign-constrained (Purkinje-cell-like) neuron
(Cover 1965; Gardner 1988; Amit, Wong & Campbell 1989; Brunel, Hakim, Isope,
Nadal & Barbour 2004).

Model. A threshold unit receives N binary inputs xi_i in {0, 1} with coding
level f (P(xi_i = 1) = f, independent) and must produce a prescribed binary
output sigma in {-1, +1} for each of P random patterns:

    sigma^mu (sum_i w_i xi_i^mu - theta) > 0 ,   mu = 1 .. P .

The load is alpha = P / N. Two cases:
  unconstrained   w_i real (the classical perceptron);
  sign-constrained w_i >= 0 (all synapses excitatory, as for parallel fibres
                  onto a Purkinje cell; inhibition is lumped into theta).
The threshold theta is learned in both cases. Targets are drawn in balanced
+1/-1 pairs (output coding level exactly 1/2 for every even P; a choice made
here to remove the target-imbalance part of the set-to-set variability).

Learning rule (Rosenblatt's perceptron rule; for the constrained case the
weights are clipped at zero after each update, Amit, Wong & Campbell 1989):
patterns are presented online in a fresh random order every epoch, and for a
misclassified pattern (sigma h <= 0, h = w.xi - theta)

    w     <- w + eta sigma xi        then, if sign-constrained, w <- max(w, 0)
    theta <- theta - eta b sigma ,

with eta = 1, w = 0 and theta = 0 at the start, and a bias-input amplitude
b = sqrt(N f) (the threshold's own learning rate; with b = 1 the threshold
lags the common-mode drive f sum_i w_i and the constrained rule barely
converges in exploratory runs). A set counts as learned when an epoch ends
with every pattern correct, within MAX_EPOCHS epochs. No integrator: the
model is a discrete-time map, one update per presented pattern.

Theory used for validation.
(a) Cover (1965) function counting: P points in general position in D
    dimensions admit C(P, D) = 2 sum_{k=0}^{D-1} binom(P-1, k) homogeneously
    separable dichotomies; with a free threshold D = N + 1, so the
    probability that a random dichotomy is separable is
    C(P, N+1) / 2^P, with its 50% point at P = 2(N + 1) and alpha_c -> 2.
    (Binary patterns are not exactly in general position; the check below
    measures how much that matters at N = 200.)
(b) Gardner (1988) / Amit et al. (1989) / Brunel et al. (2004): with
    non-negative weights and output coding 1/2, alpha_c = 1 at zero margin.
(c) Brunel et al. (2004): at capacity (zero margin) the weight distribution
    is a delta function at zero holding half the synapses plus a truncated
    Gaussian, i.e. a silent fraction of 1/2.

Validation.
(1) Roadmap: the 50% point of the learning-rule success probability, and of
    exact feasibility from a linear program (scipy.optimize.linprog, HiGHS;
    find w, theta with sigma(w.xi - theta) >= 1, w >= 0 if constrained), is
    within 10% of alpha_c = 2 (unconstrained) and 1 (constrained) at N = 200.
    50% points come from a least-squares probit fit to the success
    fractions. Every set the rule learned must be LP-feasible.
(2) The LP success curve for unconstrained weights vs Cover's closed form:
    50% point within 5% of 2(N+1)/N, and the largest difference in
    probability is printed.
(3) Roadmap: silent synapses at capacity. For independent random pattern
    sequences the finite-N capacity P* of each sequence is found by LP
    bisection, and the maximal-stability solution (min ||w||^2 subject to
    sigma(w.xi - theta) >= 1, w >= 0; scipy.optimize.minimize,
    trust-constr) is computed at P* and at smaller loads. The mean silent
    fraction (w_i < 1e-4 max w) at P* must be within 0.1 of 1/2.
    Silent fractions of the perceptron-rule solutions are printed too.

RNG: NumPy PCG64 seeded with SEED (printed); one spawned stream per
experiment. SciPy is used only for the LP, the QP and the probit fits.
"""

from pathlib import Path
import time as _time

import numpy as np
from scipy.special import gammaln, erfc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import linprog, minimize, LinearConstraint, Bounds, curve_fit   # validation only

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "figures"

# ---------------------------------------------------------------------------
# Parameters
SEED = 2004
N = 200                      # synapses
F = 0.5                      # input coding level
ETA = 1.0                    # learning rate
B_THETA = np.sqrt(N * F)     # bias-input amplitude (threshold learning rate)
MAX_EPOCHS = 2000
N_SETS = 32                  # pattern sets per load
ALPHA_FREE = np.round(np.arange(1.2, 2.41, 0.1), 3)
ALPHA_SIGN = np.round(np.arange(0.6, 1.21, 0.05), 3)
N_SEQ = 12                   # sequences for the at-capacity analysis
LOAD_FRACS = (0.5, 0.75, 0.9, 1.0)   # fractions of P* at which the QP is solved
SILENT_REL = 1e-4            # w_i < SILENT_REL * max w counts as silent
QP_MAXITER = 3000            # trust-constr iteration cap

# Tolerances
ALPHA_TOL = 0.10             # roadmap: relative error of 50% points
COVER_TOL = 0.05             # LP 50% point vs Cover's 2(N+1)/N
SILENT_TOL = 0.10            # roadmap: at-capacity silent fraction vs 1/2


# ---------------------------------------------------------------------------
# Model
def make_sets(rng, n_sets, P):
    """Binary input patterns (n_sets, P, N) and balanced +-1 targets (n_sets, P)."""
    X = (rng.random((n_sets, P, N)) < F).astype(float)
    S = np.empty((n_sets, P))
    npair = (P + 1) // 2
    pair = np.where(rng.random((n_sets, npair)) < 0.5, 1.0, -1.0)
    S_full = np.stack([pair, -pair], axis=2).reshape(n_sets, 2 * npair)
    S[:] = S_full[:, :P]
    return X, S


def perceptron(X, S, constrained, rng, max_epochs=MAX_EPOCHS):
    """Online perceptron rule run on many independent problems in parallel.
    X (T, P_max, N), S (T, P_max); rows with S = 0 are padding (sets with
    fewer patterns) and are never presented. Returns epochs to convergence
    (-1 = not learned within max_epochs), weights and thresholds."""
    T, P, _ = X.shape
    W = np.zeros((T, N)); th = np.zeros(T)
    epochs = np.full(T, -1)
    active = np.arange(T)
    for ep in range(max_epochs + 1):
        H = np.einsum("tpn,tn->tp", X[active], W[active]) - th[active][:, None]
        Sa = S[active]
        wrong = ((Sa * H <= 0) & (Sa != 0)).any(axis=1)
        epochs[active[~wrong]] = ep
        active = active[wrong]
        if active.size == 0 or ep == max_epochs:
            break
        order = rng.permuted(np.tile(np.arange(P), (active.size, 1)), axis=1)
        w, t = W[active], th[active]
        Xa, Sa, r = X[active], S[active], np.arange(active.size)
        for k in range(P):
            mu = order[:, k]
            x, s = Xa[r, mu], Sa[r, mu]
            g = np.where((s * (np.einsum("tn,tn->t", x, w) - t) <= 0) & (s != 0), ETA * s, 0.0)
            w += g[:, None] * x
            t -= B_THETA * g
            if constrained:
                np.maximum(w, 0.0, out=w)
        W[active], th[active] = w, t
    return epochs, W, th


def simulate():
    """All loads of one weight class are learned together in one padded batch."""
    rng0 = np.random.Generator(np.random.PCG64(SEED))
    r_free, r_sign, r_seq = rng0.spawn(3)
    out = {}
    for name, alphas, constrained, rng in (("free", ALPHA_FREE, False, r_free),
                                           ("sign", ALPHA_SIGN, True, r_sign)):
        Ps = [int(round(a * N)) for a in alphas]
        P_max = max(Ps)
        sets = [make_sets(rng, N_SETS, P) for P in Ps]
        t0 = _time.time()
        feas = [np.array([lp_feasible(X[i], S[i], constrained) for i in range(N_SETS)])
                for X, S in sets]
        t_lp = _time.time() - t0
        # the rule can only converge on a separable set, so only LP-feasible sets are trained
        idx = [(j, i) for j in range(len(Ps)) for i in range(N_SETS) if feas[j][i]]
        Xb = np.zeros((len(idx), P_max, N)); Sb = np.zeros((len(idx), P_max))
        for k, (j, i) in enumerate(idx):
            Xb[k, :Ps[j]] = sets[j][0][i]
            Sb[k, :Ps[j]] = sets[j][1][i]
        t0 = _time.time()
        ep_b, W_b, th_b = perceptron(Xb, Sb, constrained, rng)
        rows = [dict(alpha=a, P=P, X=sets[j][0], S=sets[j][1], feasible=feas[j],
                     epochs=np.full(N_SETS, -1), W=np.zeros((N_SETS, N)), th=np.zeros(N_SETS))
                for j, (a, P) in enumerate(zip(alphas, Ps))]
        for k, (j, i) in enumerate(idx):
            rows[j]["epochs"][i] = ep_b[k]; rows[j]["W"][i] = W_b[k]; rows[j]["th"][i] = th_b[k]
        out[name] = dict(rows=rows, constrained=constrained, time=_time.time() - t0, t_lp=t_lp)
    out["rng_seq"] = r_seq
    return out


# ---------------------------------------------------------------------------
# Validation tools
def lp_feasible(X, S, constrained):
    """Exact feasibility of sigma(w.xi - theta) >= 1 (w >= 0 if constrained) by
    LP (HiGHS). A feasible answer is verified on the returned point; if HiGHS
    returns no clear status, a phase-1 LP (minimise the total slack) decides."""
    P = len(S)
    A = -(S[:, None] * np.hstack([X, -np.ones((P, 1))]))
    bounds = ([(0, None)] if constrained else [(None, None)]) * N + [(None, None)]
    r = linprog(np.zeros(N + 1), A_ub=A, b_ub=-np.ones(P), bounds=bounds, method="highs")
    if r.status == 0:
        z = r.x
        assert (A @ z).max() <= -1 + 1e-6, "LP point violates constraints"
        return True
    if r.status == 2:
        return False
    # phase 1: variables (w, theta, slack), minimise sum(slack)
    A1 = np.hstack([A, -np.eye(P)])
    r = linprog(np.r_[np.zeros(N + 1), np.ones(P)], A_ub=A1, b_ub=-np.ones(P),
                bounds=bounds + [(0, None)] * P, method="highs")
    if r.status != 0:
        raise RuntimeError(f"phase-1 LP status {r.status}: {r.message}")
    return r.fun < 1e-7


def max_stability(X, S):
    """min ||w||^2 / 2 s.t. sigma(w.xi - theta) >= 1, w >= 0 (trust-constr)."""
    P = len(S)
    A = S[:, None] * np.hstack([X, -np.ones((P, 1))])
    hess = np.diag(np.r_[np.ones(N), 0.0])
    r = minimize(lambda z: 0.5 * z[:N] @ z[:N], np.r_[np.ones(N), N * F],
                 jac=lambda z: np.r_[z[:N], 0.0], hess=lambda z: hess,
                 constraints=[LinearConstraint(A, 1.0, np.inf)],
                 bounds=Bounds(np.r_[np.zeros(N), -np.inf], np.full(N + 1, np.inf)),
                 method="trust-constr", options=dict(gtol=1e-10, xtol=1e-12, maxiter=QP_MAXITER))
    w = np.maximum(r.x[:N], 0.0)
    margin = (S * (X @ w - r.x[N])).min()
    return w, r.x[N], margin, r


def max_stability_slsqp(X, S):
    """Same QP by SLSQP, used only as a cross-check of the trust-constr solution."""
    P = len(S)
    A = S[:, None] * np.hstack([X, -np.ones((P, 1))])
    r = minimize(lambda z: 0.5 * z[:N] @ z[:N], np.r_[np.ones(N), N * F],
                 jac=lambda z: np.r_[z[:N], 0.0],
                 constraints=[dict(type="ineq", fun=lambda z: A @ z - 1.0, jac=lambda z: A)],
                 bounds=[(0, None)] * N + [(None, None)], method="SLSQP",
                 options=dict(maxiter=2000, ftol=1e-12))
    return np.maximum(r.x[:N], 0.0)


def cover_prob(P, D):
    """Probability that a random dichotomy of P points in general position in
    D dimensions is homogeneously linearly separable: C(P, D) / 2^P."""
    k = np.arange(min(D, P))
    logs = gammaln(P) - gammaln(k + 1) - gammaln(P - k) - (P - 1) * np.log(2.0)
    return float(np.exp(logs).sum())


def probit(a, a50, s):
    return 0.5 * erfc((a - a50) / (np.sqrt(2) * s))


def fit50(alphas, p, guess):
    (a50, s), _ = curve_fit(probit, alphas, p, p0=(guess, 0.05 * guess))
    return a50, abs(s)


# ---------------------------------------------------------------------------
# Validation
def validate():
    t0 = _time.time()
    print(f"Seed {SEED}; N = {N}, f = {F}, eta = {ETA}, bias amplitude b = sqrt(N f) = {B_THETA:.2f}, "
          f"{N_SETS} sets per load, at most {MAX_EPOCHS} epochs")
    sim = simulate()
    res = dict(sim=sim)
    print(f"   LP runtime {sim['free']['t_lp']:.1f} s / {sim['sign']['t_lp']:.1f} s, learning runtime "
          f"{sim['free']['time']:.1f} s / {sim['sign']['time']:.1f} s (unconstrained / sign-constrained); "
          f"the rule is run only on LP-feasible sets")
    fails = []
    for name, target in (("free", 2.0), ("sign", 1.0)):
        d = sim[name]
        label = "unconstrained" if name == "free" else "sign-constrained (w >= 0)"
        print(f"\n1. {label}: success probability vs alpha = P/N")
        p_learn, p_lp, med_ep, silent_rule, inconsistent = [], [], [], [], 0
        for row in d["rows"]:
            feas = row["feasible"]
            learned = row["epochs"] >= 0
            # independent certificate: the learned weights classify every pattern
            for i in np.flatnonzero(learned):
                h = row["X"][i] @ row["W"][i] - row["th"][i]
                inconsistent += int(np.any(row["S"][i] * h <= 0))
                if d["constrained"]: inconsistent += int(np.any(row["W"][i] < 0))
            p_learn.append(learned.mean()); p_lp.append(feas.mean())
            med_ep.append(np.median(row["epochs"][learned]) if learned.any() else np.nan)
            silent_rule.append(np.mean((row["W"][learned] == 0).mean(axis=1)) if learned.any() else np.nan)
            extra = f", silent fraction {silent_rule[-1]:.3f}" if d["constrained"] and learned.any() else ""
            print(f"   alpha {row['alpha']:.2f} (P = {row['P']}): learned {learned.mean():.3f}, "
                  f"LP-feasible {feas.mean():.3f}, median epochs {med_ep[-1]:.0f}{extra}")
        p_learn, p_lp = np.array(p_learn), np.array(p_lp)
        alphas = np.array([r["alpha"] for r in d["rows"]])
        a_learn, s_learn = fit50(alphas, p_learn, target * 0.9)
        a_lp, s_lp = fit50(alphas, p_lp, target)
        e_learn, e_lp = a_learn / target - 1, a_lp / target - 1
        print(f"   50% point, learning rule: alpha = {a_learn:.4f} ({e_learn*100:+.2f}% vs {target:g}; "
              f"width {s_learn:.3f})")
        print(f"   50% point, LP feasibility: alpha = {a_lp:.4f} ({e_lp*100:+.2f}% vs {target:g}; "
              f"width {s_lp:.3f})")
        print(f"   learned sets whose weights fail to classify every pattern (or have w < 0): {inconsistent}")
        res[name] = dict(alphas=alphas, p_learn=p_learn, p_lp=p_lp, med_ep=np.array(med_ep),
                         silent_rule=np.array(silent_rule), a_learn=a_learn, a_lp=a_lp,
                         s_learn=s_learn, s_lp=s_lp, e_learn=e_learn, e_lp=e_lp)
        if abs(e_learn) >= ALPHA_TOL: fails.append(f"{name} learning 50% point {a_learn:.3f}")
        if abs(e_lp) >= ALPHA_TOL: fails.append(f"{name} LP 50% point {a_lp:.3f}")
        if inconsistent: fails.append(f"{name}: {inconsistent} learned sets not actually solved")

    # (2) Cover
    fr = res["free"]
    a_fine = np.linspace(ALPHA_FREE[0], ALPHA_FREE[-1], 300)
    fr["cover_fine"] = (a_fine, np.array([cover_prob(int(round(a * N)), N + 1) for a in a_fine]))
    cov = np.array([cover_prob(int(round(a * N)), N + 1) for a in fr["alphas"]])
    a_cover = 2 * (N + 1) / N
    e_cover = fr["a_lp"] / a_cover - 1
    d_max = np.max(np.abs(fr["p_lp"] - cov))
    print(f"\n2. LP feasibility (unconstrained) vs Cover's C(P, N+1)/2^P")
    print(f"   Cover 50% point 2(N+1)/N = {a_cover:.4f}; LP fit {fr['a_lp']:.4f} ({e_cover*100:+.2f}%, "
          f"tolerance {COVER_TOL*100:.0f}%); Cover probit width {np.sqrt(2*(N+1))/N:.4f} vs LP fit {fr['s_lp']:.4f}")
    print(f"   max |P_LP - P_Cover| over the grid: {d_max:.3f} "
          f"(binomial SE at p = 1/2 with {N_SETS} sets: {0.5/np.sqrt(N_SETS):.3f})")
    if abs(e_cover) >= COVER_TOL: fails.append(f"LP vs Cover 50% point {e_cover*100:.2f}%")

    # (3) at capacity
    rng = sim["rng_seq"]
    P_max = int(1.4 * N)
    seqs = []
    print(f"\n3. Maximal-stability solutions, sign-constrained, {N_SEQ} pattern sequences")
    for q in range(N_SEQ):
        X, S = make_sets(rng, 1, P_max)
        X, S = X[0], S[0]
        lo, hi = N // 2, P_max            # LP-feasible at lo, infeasible at hi
        assert lp_feasible(X[:lo], S[:lo], True) and not lp_feasible(X, S, True)
        while hi - lo > 1:
            m = (lo + hi) // 2
            if lp_feasible(X[:m], S[:m], True): lo = m
            else: hi = m
        Pstar = lo
        rows = []
        for fr_ in LOAD_FRACS:
            P = max(2, int(round(fr_ * Pstar)))
            w, th, margin, r = max_stability(X[:P], S[:P])
            sil = np.mean(w < SILENT_REL * w.max())
            kappa = 1.0 / (np.linalg.norm(w) * np.sqrt(F * (1 - F)))
            rows.append(dict(P=P, w=w, th=th, margin=margin, silent=sil, kappa=kappa, status=r.status,
                             silent_1e3=np.mean(w < 1e-3 * w.max()), obj=0.5 * w @ w))
        P0 = rows[0]["P"]
        w_s = max_stability_slsqp(X[:P0], S[:P0])
        seqs.append(dict(Pstar=Pstar, rows=rows, sil_slsqp=np.mean(w_s < SILENT_REL * w_s.max()),
                         obj_rel=abs(0.5 * w_s @ w_s / rows[0]["obj"] - 1)))
        print(f"   seq {q:2d}: P* = {Pstar} (alpha* = {Pstar/N:.3f}); silent fraction at "
              + ", ".join(f"{f_:.2f}P* {r_['silent']:.3f}" for f_, r_ in zip(LOAD_FRACS, rows))
              + f"; kappa at P* {rows[-1]['kappa']:.2e}, min constraint {rows[-1]['margin']:.6f}, "
              f"status {rows[-1]['status']}")
    sil = np.array([[r_["silent"] for r_ in s["rows"]] for s in seqs])
    Pst = np.array([s["Pstar"] for s in seqs])
    sil_cap = sil[:, -1].mean()
    print(f"   alpha* = P*/N: mean {Pst.mean()/N:.4f}, SD {Pst.std(ddof=1)/N:.4f}")
    for j, f_ in enumerate(LOAD_FRACS):
        print(f"   load {f_:.2f} P*: silent fraction {sil[:, j].mean():.4f} +- {sil[:, j].std(ddof=1):.4f} (SD)")
    min_margin = min(r_["margin"] for s in seqs for r_ in s["rows"])
    d_sil = max(abs(s["sil_slsqp"] - s["rows"][0]["silent"]) for s in seqs)
    d_obj = max(s["obj_rel"] for s in seqs)
    d_thr = max(abs(r_["silent_1e3"] - r_["silent"]) for s in seqs for r_ in s["rows"])
    capped = sum(r_["status"] == 0 for s in seqs for r_ in s["rows"])
    print(f"   cross-checks: SLSQP vs trust-constr at 0.5 P*: max |silent fraction difference| {d_sil:.3f}, "
          f"max relative objective difference {d_obj:.1e}; silent threshold 1e-3 vs 1e-4 of max w: "
          f"max difference {d_thr:.3f}; {capped} of {len(seqs)*len(LOAD_FRACS)} QPs stopped at the "
          f"{QP_MAXITER}-iteration cap")
    print(f"   at P*: mean silent fraction {sil_cap:.4f} vs 1/2 (tolerance {SILENT_TOL}); "
          f"smallest constraint value {min_margin:.6f} (should be >= 1)")
    if abs(sil_cap - 0.5) >= SILENT_TOL: fails.append(f"silent fraction at capacity {sil_cap:.3f}")
    if min_margin < 1 - 1e-4: fails.append("QP solution violates constraints")
    res.update(seqs=seqs, sil=sil, Pst=Pst, sil_cap=sil_cap, a_cover=a_cover, e_cover=e_cover, d_max=d_max)

    print(f"\nSummary: unconstrained alpha_c {res['free']['a_learn']:.3f} (rule) / {res['free']['a_lp']:.3f} (LP) "
          f"vs 2; sign-constrained {res['sign']['a_learn']:.3f} / {res['sign']['a_lp']:.3f} vs 1; "
          f"LP vs Cover {e_cover*100:+.2f}%; silent fraction at capacity {sil_cap:.3f}")
    print(f"Runtime {(_time.time()-t0):.1f} s")
    assert not fails, "; ".join(fails)
    print("All sign-constrained perceptron checks passed.")
    return res


# ---------------------------------------------------------------------------
# Figure
def plot(res):
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
    af = np.linspace(0.3, 2.8, 400)
    for a, name, target in ((ax[0, 0], "free", 2.0), (ax[0, 1], "sign", 1.0)):
        d = res[name]
        a.plot(d["alphas"], d["p_learn"], "o", color="C0", label=f"perceptron rule (≤ {MAX_EPOCHS} epochs)")
        a.plot(d["alphas"], d["p_lp"], "s", color="C1", mfc="none", label="LP feasibility")
        rng_ = (af > d["alphas"][0] - 0.05) & (af < d["alphas"][-1] + 0.05)
        a.plot(af[rng_], probit(af[rng_], d["a_learn"], d["s_learn"]), "-", color="C0", lw=1)
        a.plot(af[rng_], probit(af[rng_], d["a_lp"], d["s_lp"]), "-", color="C1", lw=1)
        if name == "free":
            x, y = d["cover_fine"]
            a.plot(x, y, "k--", lw=1.2, label="Cover C(P, N+1)/2^P")
        a.axvline(target, color="r", ls=":", label=f"α_c = {target:g} (N → ∞)")
        a.axvspan(target * 0.9, target * 1.1, color="r", alpha=0.07)
        a.set(xlabel="α = P/N", ylabel="fraction of sets solved",
              title=("unconstrained weights" if name == "free" else "non-negative weights") +
              f": 50% at {d['a_learn']:.3f} (rule), {d['a_lp']:.3f} (LP)")
        a.legend(fontsize=7, loc="lower left")

    a = ax[0, 2]
    for name, c, lab in (("free", "C2", "unconstrained"), ("sign", "C3", "w ≥ 0")):
        d = res[name]
        a.semilogy(d["alphas"] / (2.0 if name == "free" else 1.0), d["med_ep"], "o-", color=c, ms=4, label=lab)
    a.set(xlabel="α / α_c", ylabel="median epochs to learn (learned sets)",
          title="Learning time diverges near capacity")
    a.legend(fontsize=8)

    a = ax[1, 0]
    sil = res["sil"]
    fr = np.array(LOAD_FRACS)
    alph = np.array([[r["P"] / N for r in s["rows"]] for s in res["seqs"]])
    for q in range(len(res["seqs"])):
        a.plot(alph[q], sil[q], "-", color="0.75", lw=0.8)
    a.errorbar(alph.mean(0), sil.mean(0), yerr=sil.std(0, ddof=1), fmt="o-", color="C3", capsize=3,
               label="maximal-stability solution (mean ± SD)")
    d = res["sign"]
    ok = ~np.isnan(d["silent_rule"])
    a.plot(d["alphas"][ok], d["silent_rule"][ok], "s", color="C0", mfc="none", label="perceptron-rule solutions")
    a.axhline(0.5, color="r", ls=":", label="Brunel et al. (2004): 1/2 at capacity")
    a.set(xlabel="α = P/N", ylabel="fraction of silent synapses (w = 0)", ylim=(0, 1),
          title=f"Silent synapses; at each sequence's capacity P*: {res['sil_cap']:.3f}")
    a.legend(fontsize=7)

    a = ax[1, 1]
    wcap = np.concatenate([s["rows"][-1]["w"] / np.sqrt(np.mean(s["rows"][-1]["w"] ** 2)) for s in res["seqs"]])
    zero = np.concatenate([s["rows"][-1]["w"] < SILENT_REL * s["rows"][-1]["w"].max() for s in res["seqs"]])
    nz = wcap[~zero]
    a.hist(nz, bins=40, density=True, color="C3", alpha=0.6,
           label=f"non-zero weights ({len(nz)/len(wcap):.2f} of all)")
    x = np.linspace(0, nz.max(), 200)
    s2 = np.mean(nz ** 2)
    a.plot(x, 2 / np.sqrt(2 * np.pi * s2) * np.exp(-x ** 2 / (2 * s2)), "k-", lw=1.2,
           label="half-Gaussian, same 2nd moment")
    a.set(xlabel="w / rms(w), at P*", ylabel="density of non-zero weights",
          title=f"Weights at capacity: {np.mean(zero):.2f} at zero (pooled over {len(res['seqs'])} sequences)")
    a.legend(fontsize=7)

    a = ax[1, 2]
    kap = np.array([[r["kappa"] for r in s["rows"]] for s in res["seqs"]])
    for q in range(len(res["seqs"])):
        a.plot(alph[q], kap[q], "o-", color="C3", ms=3, lw=0.8, alpha=0.7)
    a.axvline(1.0, color="r", ls=":")
    a.set(yscale="log", xlabel="α = P/N", ylabel="κ = 1 / (‖w‖ √(f(1−f)))",
          title="Maximal stability of w ≥ 0 solutions\n(per sequence, up to its LP capacity P*)")

    fig.suptitle(f"Capacity of a perceptron with non-negative weights (N = {N}, f = {F}); "
                 "Gardner 1988, Brunel et al. 2004")
    fig.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    out = FIGURES / "sign_constrained_perceptron.png"
    fig.savefig(out, dpi=150)
    print(f"Figure written to {out}")


if __name__ == "__main__":
    res = validate()
    plot(res)
