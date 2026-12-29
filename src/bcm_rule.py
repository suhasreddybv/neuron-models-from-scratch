"""BCM rule with a sliding modification threshold (Bienenstock, Cooper & Munro
1982; in the objective-function form of Intrator & Cooper 1992).

Model. A linear rate neuron y = w . x receives on every presentation one of K
linearly independent input patterns x_1 ... x_K (unit norm, in n dimensions),
pattern k drawn with probability p_k. The weights follow the BCM rule

    w <- w + eta x y (y - theta),

and the modification threshold slides with the recent mean square response,

    theta <- theta + (y^2 - theta) / tau_theta,

a running (exponentially weighted) estimate of E[y^2], the threshold of
Intrator & Cooper (1992). Responses above theta potentiate, responses
between 0 and theta depress.

Integrator. The rule is itself a discrete map, one update per presentation
(time is counted in presentations). Many independent chains run in parallel.

Closed forms used for validation (derived here from the averaged equations;
independent of the simulation code). Write y_j = w . x_j and G = X X^T for
the Gram matrix of the patterns. Averaging over patterns,

    dy_j/dt = eta sum_l G_jl p_l y_l (y_l - theta),
    dtheta/dt = (sum_l p_l y_l^2 - theta) / tau_theta.

  (a) Fixed points. Because G is invertible, every p_l y_l (y_l - theta) = 0,
      so each y_l is 0 or theta. If exactly one pattern k is selected,
      theta = p_k theta^2, so the selective fixed points are
          y_k = theta = 1/p_k,     y_l = 0 (l != k),
      for any linearly independent pattern set (Intrator & Cooper 1992).
  (b) Stability of the selective state. For orthonormal patterns (G = I)
      the Jacobian in (y_k, theta) at the fixed point is
          [[ eta, -eta ], [ 2/tau_theta, -1/tau_theta ]]
      (the other y_l decay at rate eta p_l/p_k), with determinant
      eta/tau_theta > 0 and trace eta - 1/tau_theta. The selective state
      therefore loses stability in a Hopf bifurcation at
          tau_theta* = 1/eta,
      independent of p_k; a perturbation grows at sigma = (eta - 1/tau)/2
      with angular frequency omega = sqrt(eta/tau - sigma^2).
  (c) Linear noise. Linearising the one-presentation map at the fixed point,
      with b = 1 when pattern k is shown (probability p) and 0 otherwise,
          A_b = [[1 + b eta y*, -b eta y*], [2 b y*/tau, 1 - 1/tau]],
      and the only additive noise is y*^2 (b - p)/tau on theta. The
      stationary covariance solves
          Sigma = p A_1 Sigma A_1^T + (1-p) A_0 Sigma A_0^T + Q,
          Q_thth = y*^4 p (1-p) / tau^2,
      whose operator reaches spectral radius 1 at the second-moment bound,
      O(eta) below 1/eta. The mean map p A_1 + (1-p) A_0 has its bound at
      (1 - eta)/eta.

Validation (validate()):
1. Non-orthogonal patterns (K = 4 in n = 8, |G_jl| up to 0.66),
   p = (0.4, 0.3, 0.2, 0.1), eta = 2.5e-4, tau_theta = 0.2/eta, 32 chains
   from random w with initial responses uniform in (0, 1), 1.2e6
   presentations. The Jacobian of the averaged equations is checked to be
   stable at all four selective fixed points. Each chain ends selective for
   one pattern; its responses averaged over the last 4e5 presentations match
   (a): |y_k p_k - 1| < 1% and |y_l| p_k < 1%. The threshold tracks the
   response: |<theta>/<E_pattern y^2> - 1| < 1% over the same window.
2. Orthonormal patterns, eta = 1e-3, pattern 1 (p = 0.4) selected.
   2a. 300 pairs of chains fed common pattern sequences, one member started
       with theta displaced by 1%, tau_theta eta = 0.5 ... 0.9: the fitted
       decay rate and frequency of the mean difference match (b),
       |sigma - closed form| < 0.02 eta and omega within 5%.
   2b. 400 chains per tau_theta eta = 0.5 ... 1.5 run for 1.5e5
       presentations from the fixed point: stationary SD of theta matches
       (c) within 10% for tau_theta eta <= 0.8.
   2c. The fraction of chains whose theta leaves +/-50% of theta* rises
       through 0.5 within 10% of tau_theta* = 1/eta (the roadmap criterion).

RNG: NumPy PCG64 seeded with SEED (printed), one spawned stream per
experiment. SciPy is used only for curve fitting and root finding in
validate().
"""

from pathlib import Path
import time as _time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit, brentq

# ---------------------------------------------------------------- parameters
SEED = 1982
K, NDIM = 4, 8
P = np.array([0.4, 0.3, 0.2, 0.1])          # pattern probabilities
# experiment 1: fixed points with non-orthogonal patterns
ETA1 = 2.5e-4
TAU1 = 0.2 / ETA1                           # tau_theta (presentations)
M1 = 32
STEPS1 = 1_200_000
AVG1 = 400_000                              # averaging window at the end
Y0_MAX = 1.0
# experiment 2: stability of the selective state, orthonormal patterns
ETA2 = 1e-3
K_SEL = 0                                   # selected pattern (p = 0.4)
# 2a: mean linear response to a displacement of theta (stable side)
TAU_ETA_A = np.array([0.5, 0.6, 0.7, 0.8, 0.9])
M2A = 300
STEPS2A = 25_000
REC2A = 50
DTHETA0 = 0.01                              # relative displacement of theta
# 2b/2c: long runs from the fixed point across the bound
TAU_ETA = np.round(np.arange(0.5, 1.501, 0.1), 2)
M2 = 400
STEPS2 = 150_000
BURN2 = 30_000                              # discarded before stationary statistics
ESCAPE = 0.5                                # |theta/theta* - 1| that counts as escape

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- model
def make_patterns(rng, orthonormal):
    A = rng.standard_normal((NDIM, K))
    if orthonormal:
        Q, R = np.linalg.qr(A)
        return (Q * np.sign(np.diag(R))).T  # (K, NDIM)
    X = A.T
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def bcm_run(rng, X, w, theta, eta, tau, steps, rec, cap=1e3, n_streams=None):
    """Online BCM for a batch of chains. w: (M, NDIM), theta, tau: (M,).
    Returns recorded responses Y (T, M, K) and thresholds (T, M).
    Chains whose response exceeds `cap` are frozen and flagged. With
    n_streams, chain m sees the same pattern sequence as chain
    m mod n_streams (common random numbers)."""
    w, theta = w.copy(), theta.copy()
    M = w.shape[0]
    ns = M if n_streams is None else n_streams
    share = np.arange(M) % ns
    cdf = np.cumsum(P)
    alive = np.ones(M, bool)
    Ys, Th = [w @ X.T], [theta.copy()]
    for s in range(1, steps + 1):
        idx = np.searchsorted(cdf, rng.random(ns))[share]
        x = X[idx]
        y = np.einsum("mi,mi->m", w, x)
        a = alive.astype(float)
        w += (eta * a * y * (y - theta))[:, None] * x
        theta += a * (y * y - theta) / tau
        alive &= np.abs(y) < cap
        if s % rec == 0:
            Ys.append(w @ X.T)
            Th.append(theta.copy())
    return np.array(Ys), np.array(Th), alive


def bcm_long(rng, X, w, theta, eta, tau, steps, burn, yst, cap=1e3):
    """Long online runs. Returns per chain the step of first escape
    (|theta/yst - 1| > ESCAPE; -1 if none), the mean and variance of theta
    over steps > burn while not yet escaped, and a short trace of chain 0
    of each tau block."""
    w, theta = w.copy(), theta.copy()
    M = w.shape[0]
    cdf = np.cumsum(P)
    first = np.full(M, -1)
    s1 = np.zeros(M); s2 = np.zeros(M); n = np.zeros(M)
    for s in range(1, steps + 1):
        idx = np.searchsorted(cdf, rng.random(M))
        x = X[idx]
        y = np.einsum("mi,mi->m", w, x)
        y = np.clip(y, -cap, cap)
        w += (eta * y * (y - theta))[:, None] * x
        theta += (y * y - theta) / tau
        np.clip(theta, -cap * cap, cap * cap, out=theta)
        out = np.abs(theta / yst - 1) > ESCAPE
        first[(first < 0) & out] = s
        if s > burn:
            ok = first < 0
            s1 += ok * theta; s2 += ok * theta ** 2; n += ok
    nn = np.maximum(n, 1)
    mean = s1 / nn
    return dict(first=first, mean=mean, var=s2 / nn - mean ** 2, n=n)


def map_matrices(eta, tau, yst, p):
    """Linearised one-presentation map of (y_k, theta) at the selective fixed
    point (orthonormal patterns), for pattern k shown (b = 1) or not (b = 0)."""
    A = lambda b: np.array([[1 + b * eta * yst, -b * eta * yst],
                            [2 * yst * b / tau, 1 - 1 / tau]])
    return A(1), A(0)


def second_moment(eta, tau, yst, p):
    """Linear-noise closed form: stationary covariance of (y_k, theta) from
    Sigma = p A1 Sigma A1^T + (1-p) A0 Sigma A0^T + Q, with the threshold
    noise Q_thth = yst^4 p (1-p) / tau^2 (derived here). Returns the
    covariance and the spectral radius of the second-moment operator."""
    A1, A0 = map_matrices(eta, tau, yst, p)
    L = p * np.kron(A1, A1) + (1 - p) * np.kron(A0, A0)
    Q = np.zeros(4)
    Q[3] = yst ** 4 * p * (1 - p) / tau ** 2
    S = np.linalg.solve(np.eye(4) - L, Q).reshape(2, 2)
    return S, np.abs(np.linalg.eigvals(L)).max()


def jacobian(G, k, eta, tau):
    """Jacobian of the averaged ODE in (y_1..y_K, theta) at the selective
    fixed point for pattern k."""
    d = -P / P[k]
    d[k] = 1.0
    J = np.zeros((K + 1, K + 1))
    J[:K, :K] = eta * G * d[None, :]
    J[:K, K] = -eta * G[:, k]
    J[K, k] = 2.0 / tau
    J[K, K] = -1.0 / tau
    return J


def sigma_cf(tau_eta, eta):
    tau = tau_eta / eta
    return 0.5 * (eta - 1.0 / tau)


def omega_cf(tau_eta, eta):
    tau = tau_eta / eta
    return np.sqrt(eta / tau - sigma_cf(tau_eta, eta) ** 2)


# ---------------------------------------------------------------- simulate
def simulate():
    ss = np.random.SeedSequence(SEED)
    s_x1, s_x2, s_w0, s_r1, s_r2, s_r3 = ss.spawn(6)
    X1 = make_patterns(np.random.Generator(np.random.PCG64(s_x1)), orthonormal=False)
    X2 = make_patterns(np.random.Generator(np.random.PCG64(s_x2)), orthonormal=True)

    g = np.random.Generator(np.random.PCG64(s_w0))
    # random initial responses in (0, Y0_MAX) to every pattern; with all
    # responses negative BCM decays to the trivial state w . x_j = 0 instead
    y0 = g.uniform(0, Y0_MAX, (M1, K))
    w0 = y0 @ np.linalg.pinv(X1).T
    th0 = np.full(M1, 0.5)
    t0 = _time.time()
    Y1, T1, al1 = bcm_run(np.random.Generator(np.random.PCG64(s_r1)), X1, w0, th0,
                          ETA1, np.full(M1, TAU1), STEPS1, rec=100)
    print(f"experiment 1: {STEPS1} presentations x {M1} chains, eta = {ETA1:g}, "
          f"tau_theta = {TAU1:g} ({_time.time()-t0:.1f} s)")

    # experiment 2a. layout (tau, pair, chain): pair 0 displaced, pair 1 at
    # the fixed point, both fed the same pattern sequence; their difference
    # is the response to the displacement with the common noise cancelled
    yst = 1.0 / P[K_SEL]
    nt = len(TAU_ETA_A)
    tau = np.repeat(TAU_ETA_A / ETA2, 2 * M2A)
    w = np.tile(yst * X2[K_SEL], (nt * 2 * M2A, 1))
    th = np.tile(np.repeat([yst * (1 + DTHETA0), yst], M2A), nt)
    t0 = _time.time()
    _, T2a, _ = bcm_run(np.random.Generator(np.random.PCG64(s_r2)), X2, w, th, ETA2, tau,
                        STEPS2A, rec=REC2A, n_streams=M2A)
    T2a = T2a.reshape(T2a.shape[0], nt, 2, M2A)
    print(f"experiment 2a: {STEPS2A} presentations x {nt} tau values x {M2A} chain pairs, "
          f"eta = {ETA2:g} ({_time.time()-t0:.1f} s)")

    # experiment 2b/2c: long runs from the fixed point; record the running
    # moments of theta after burn-in and the first escape of each chain
    nt = len(TAU_ETA)
    tau = np.repeat(TAU_ETA / ETA2, M2)
    w = np.tile(yst * X2[K_SEL], (nt * M2, 1))
    th = np.full(nt * M2, yst)
    t0 = _time.time()
    st = bcm_long(np.random.Generator(np.random.PCG64(s_r3)), X2, w, th, ETA2, tau,
                  STEPS2, BURN2, yst)
    print(f"experiment 2b/2c: {STEPS2} presentations x {nt} tau values x {M2} chains "
          f"({_time.time()-t0:.1f} s)")
    st = {k: v.reshape(nt, M2) if v.ndim == 1 else v for k, v in st.items()}
    return dict(X1=X1, X2=X2, Y1=Y1, T1=T1, al1=al1, T2a=T2a, st=st)


# ---------------------------------------------------------------- validate
def validate(R):
    V = {}
    X1 = R["X1"]
    G1 = X1 @ X1.T
    off = np.abs(G1[np.triu_indices(K, 1)])
    print("\n1. Selective fixed points, non-orthogonal patterns")
    print(f"   Gram off-diagonal |G_jl|: max {off.max():.3f}, mean {off.mean():.3f}")
    for k in range(K):
        lam = np.linalg.eigvals(jacobian(G1, k, ETA1, TAU1)).real.max()
        print(f"   averaged-ODE Jacobian at fixed point {k+1}: max Re lambda = {lam/ETA1:+.4f} eta")
        assert lam < 0
    nav = AVG1 // 100
    Ym = R["Y1"][-nav:].mean(0)               # (M, K)
    Tm = R["T1"][-nav:].mean(0)
    Y2m = (R["Y1"][-nav:] ** 2 * P).sum(2).mean(0)   # <E_pattern[y^2]>
    assert R["al1"].all()
    sel = np.argmax(Ym * P, axis=1)
    rel_sel = np.array([Ym[m, sel[m]] * P[sel[m]] - 1 for m in range(M1)])
    rel_off = np.array([np.max(np.abs(np.delete(Ym[m], sel[m]))) * P[sel[m]] for m in range(M1)])
    rel_th = Tm / Y2m - 1
    rel_thcf = np.array([Tm[m] * P[sel[m]] - 1 for m in range(M1)])
    counts = np.bincount(sel, minlength=K)
    print(f"   chains selective for patterns 1..4: {counts.tolist()}")
    for k in range(K):
        mk = sel == k
        if mk.any():
            print(f"   pattern {k+1} (p = {P[k]}): closed form y = {1/P[k]:.4f}; "
                  f"simulated {Ym[mk, k].mean():.4f} (range {Ym[mk, k].min():.4f}-{Ym[mk, k].max():.4f}); "
                  f"max |y_other| {np.max(np.abs(np.delete(Ym[mk], k, axis=1))):.4f}")
    print(f"   max |y_k p_k - 1| = {100*np.abs(rel_sel).max():.3f}% (tolerance 1%); "
          f"max |y_l| p_k = {100*rel_off.max():.3f}% (tolerance 1%)")
    print(f"   threshold: max |<theta>/<y^2> - 1| = {100*np.abs(rel_th).max():.3f}%, "
          f"max |<theta> p_k - 1| = {100*np.abs(rel_thcf).max():.3f}% (tolerance 1%)")
    V.update(sel=sel, Ym=Ym, rel_sel=rel_sel, rel_off=rel_off, rel_th=rel_th, counts=counts)
    assert np.abs(rel_sel).max() < 0.01 and rel_off.max() < 0.01 and np.abs(rel_th).max() < 0.01

    print("\n2. Stability of the selective state vs tau_theta, orthonormal patterns")
    assert np.allclose(R["X2"] @ R["X2"].T, np.eye(K), atol=1e-12)
    p, yst = P[K_SEL], 1.0 / P[K_SEL]
    print(f"   eta = {ETA2:g}, selected pattern p = {p}, y* = theta* = {yst:g}")
    print("   2a. mean response to a 1% displacement of theta (paired chains)")
    t = np.arange(R["T2a"].shape[0]) * REC2A
    f = lambda t, c, A, B, s, w: c + np.exp(s * t) * (A * np.cos(w * t) + B * np.sin(w * t))
    sig, om, curves = [], [], []
    for i, te in enumerate(TAU_ETA_A):
        d = (R["T2a"][:, i, 0] - R["T2a"][:, i, 1]).mean(1) / yst
        popt, _ = curve_fit(f, t, d, p0=[0, DTHETA0, 0, 0, ETA2 / np.sqrt(te)], maxfev=20000)
        sig.append(popt[3]); om.append(abs(popt[4])); curves.append(d)
    sig, om = np.array(sig), np.array(om)
    s_cf, o_cf = sigma_cf(TAU_ETA_A, ETA2), omega_cf(TAU_ETA_A, ETA2)
    for i, te in enumerate(TAU_ETA_A):
        print(f"      tau eta = {te:.1f}: sigma {sig[i]/ETA2:+.4f} eta (closed form {s_cf[i]/ETA2:+.4f}); "
              f"omega {om[i]/ETA2:.4f} eta (closed form {o_cf[i]/ETA2:.4f}, {100*(om[i]/o_cf[i]-1):+.2f}%)")
    err_s = np.abs(sig - s_cf).max() / ETA2
    err_o = np.abs(om / o_cf - 1).max()
    print(f"      max |sigma - closed form| = {err_s:.4f} eta (tolerance 0.02 eta); "
          f"max |omega/closed form - 1| = {100*err_o:.2f}% (tolerance 5%)")
    assert err_s < 0.02 and err_o < 0.05

    print("   2b. stationary SD of theta vs linear-noise closed form")
    st = R["st"]
    sd_sim, sd_cf, rho2 = [], [], []
    for i, te in enumerate(TAU_ETA):
        S, rho = second_moment(ETA2, te / ETA2, yst, p)
        rho2.append(rho)
        ok = st["first"][i] < 0
        sd_sim.append(np.sqrt(st["var"][i][ok].mean()) / yst if ok.any() else np.nan)
        sd_cf.append(np.sqrt(S[1, 1]) / yst if rho < 1 else np.nan)
    sd_sim, sd_cf = np.array(sd_sim), np.array(sd_cf)
    chk = TAU_ETA <= 0.8 + 1e-9
    rel_sd = sd_sim[chk] / sd_cf[chk] - 1
    for i in np.where(chk)[0]:
        print(f"      tau eta = {TAU_ETA[i]:.1f}: SD(theta)/theta* {sd_sim[i]:.4f} vs {sd_cf[i]:.4f} "
              f"({100*(sd_sim[i]/sd_cf[i]-1):+.2f}%)")
    print(f"      max |rel| {100*np.abs(rel_sd).max():.2f}% (tolerance 10%)")
    assert np.abs(rel_sd).max() < 0.10

    print(f"   2c. fraction of {M2} chains escaping (|theta/theta* - 1| > {ESCAPE}) within {STEPS2} presentations")
    frac = (st["first"] >= 0).mean(1)
    for i, te in enumerate(TAU_ETA):
        print(f"      tau eta = {te:.1f}: escaped {frac[i]:.3f}")
    j = np.where((frac[:-1] < 0.5) & (frac[1:] >= 0.5))[0]
    assert len(j) == 1 and np.all(np.diff(frac) >= -0.05)
    j = j[0]
    te_star = TAU_ETA[j] + (0.5 - frac[j]) * (TAU_ETA[j + 1] - TAU_ETA[j]) / (frac[j + 1] - frac[j])
    rho1 = lambda te: np.abs(np.linalg.eigvals(p * map_matrices(ETA2, te / ETA2, yst, p)[0]
                                                + (1 - p) * map_matrices(ETA2, te / ETA2, yst, p)[1])).max() - 1
    te_map = brentq(rho1, 0.5, 1.5)
    te_m2 = brentq(lambda te: second_moment(ETA2, te / ETA2, yst, p)[1] - 1, 0.5, 1.5)
    rel_star = te_star - 1.0
    print(f"      50% escape at tau_theta eta = {te_star:.4f}; averaged-ODE closed form 1 "
          f"({100*rel_star:+.2f}%, tolerance 10%)")
    print(f"      bounds of the linearised map: mean {te_map:.4f}, second moment {te_m2:.4f} (in units of 1/eta)")
    assert abs(rel_star) < 0.10
    V.update(sig=sig, om=om, s_cf=s_cf, o_cf=o_cf, err_s=err_s, err_o=err_o, t2a=t, curves=curves,
             sd_sim=sd_sim, sd_cf=sd_cf, rel_sd=rel_sd, frac=frac, te_star=te_star,
             te_map=te_map, te_m2=te_m2)
    print("\nAll checks passed.")
    return V


# ---------------------------------------------------------------- plot
def plot(R, V):
    fig, ax = plt.subplots(2, 3, figsize=(16, 9.5))
    tt = np.arange(R["Y1"].shape[0]) * 100

    a = ax[0, 0]
    for k in range(K):
        m = np.where(V["sel"] == k)[0]
        if len(m):
            a.plot(tt, R["Y1"][:, m[0], k], color=f"C{k}", lw=1, label=f"chain selective for x{k+1}: y{k+1}")
            for l in range(K):
                if l != k:
                    a.plot(tt, R["Y1"][:, m[0], l], color=f"C{k}", lw=0.5, alpha=0.4)
        a.axhline(1 / P[k], color=f"C{k}", ls="--", lw=0.8)
    a.set_xlabel("presentations")
    a.set_ylabel("response y_j = w · x_j")
    a.legend(fontsize=7, loc="upper left")
    a.set_title("A  Non-orthogonal patterns: one chain per selected pattern\n"
                "(faint: responses to the other patterns; dashed: 1/p_k)")

    a = ax[0, 1]
    for m in range(M1):
        k = V["sel"][m]
        a.plot(np.full(K - 1, 1 / P[k]), np.delete(V["Ym"][m], k), "x", color="0.5", ms=4)
        a.plot(1 / P[k], V["Ym"][m, k], "o", color=f"C{k}", ms=6, mfc="none")
    g = np.linspace(0, 11, 2)
    a.plot(g, g, "k--", lw=0.8, label="y_k = 1/p_k (closed form)")
    a.axhline(0, color="k", lw=0.5)
    a.set_xlabel("closed-form selective response 1/p_k")
    a.set_ylabel("time-averaged simulated response")
    a.legend(fontsize=8, loc="upper left")
    a.set_title(f"B  {M1} chains, counts per pattern {V['counts'].tolist()}:\n"
                f"max |y_k p_k − 1| {100*np.abs(V['rel_sel']).max():.2f}%, "
                f"others (×) max {100*V['rel_off'].max():.2f}% of 1/p_k")

    a = ax[0, 2]
    m = np.where(V["sel"] == np.bincount(V["sel"]).argmax())[0][0]
    y2 = (R["Y1"][:, m, :] ** 2 * P).sum(1)
    a.plot(tt, R["T1"][:, m], color="C3", lw=0.8, label=f"θ (online, τ_θ = {TAU1:g})")
    a.plot(tt, y2, "k--", lw=1, label="E_pattern[y²] from current w")
    a.axhline(1 / P[V["sel"][m]], color="0.5", ls=":", label="1/p_k")
    a.set_xlabel("presentations")
    a.set_ylabel("threshold")
    a.legend(fontsize=8)
    a.set_title(f"C  Sliding threshold tracks E[y²]: max |⟨θ⟩/⟨y²⟩ − 1|\n"
                f"= {100*np.abs(V['rel_th']).max():.3f}% over the last {AVG1} presentations")

    a = ax[1, 0]
    yst = 1 / P[K_SEL]
    J = lambda te: np.array([[ETA2, -ETA2], [2 * ETA2 / te, -ETA2 / te]])
    for i in (0, 2, 4):
        te = TAU_ETA_A[i]
        lam, U = np.linalg.eig(J(te))
        c = np.linalg.solve(U, np.array([0.0, DTHETA0]))
        cf = np.real((U[1] * c)[None, :] * np.exp(np.outer(V["t2a"], lam))).sum(1)
        a.plot(V["t2a"], V["curves"][i], lw=1.4, color=f"C{i}", label=f"τ_θ η = {te:.1f}")
        a.plot(V["t2a"], cf, "k--", lw=0.8)
    a.set_xlabel("presentations")
    a.set_ylabel("mean (θ_displaced − θ_reference) / θ*")
    a.legend(fontsize=8)
    a.set_title(f"D  Orthonormal patterns, η = {ETA2:g}: response to a {100*DTHETA0:.0f}% shift of θ,\n"
                f"{M2A} chain pairs (dashed: averaged ODE); max σ err {V['err_s']:.3f} η, ω err {100*V['err_o']:.1f}%")

    a = ax[1, 1]
    g = np.linspace(TAU_ETA[0], V["te_m2"] - 1e-3, 300)
    cfc = [np.sqrt(second_moment(ETA2, te / ETA2, yst, P[K_SEL])[0][1, 1]) / yst for te in g]
    a.plot(g, cfc, "k-", lw=1, label="linear-noise closed form")
    a.plot(TAU_ETA, V["sd_sim"], "o", color="C0", label="simulation (chains not yet escaped)")
    a.axvline(1, color="C3", ls="--", lw=0.8, label="τ_θ* = 1/η")
    a.set_ylim(0, 0.6)
    a.set_xlabel("τ_θ η")
    a.set_ylabel("stationary SD(θ) / θ*")
    a.legend(fontsize=8, loc="upper left")
    a.set_title(f"E  Threshold fluctuations grow towards the bound:\n"
                f"max |rel err| {100*np.abs(V['rel_sd']).max():.1f}% for τ_θ η ≤ 0.8")

    a = ax[1, 2]
    a.plot(TAU_ETA, V["frac"], "o-", color="C0", label=f"simulation, {M2} chains per point")
    a.axvline(1, color="C3", ls="--", lw=0.8, label="averaged ODE τ_θ* = 1/η")
    a.axvline(V["te_m2"], color="0.5", ls=":", lw=1, label=f"second-moment bound {V['te_m2']:.3f}/η")
    a.axhline(0.5, color="0.5", lw=0.5)
    a.set_xlabel("τ_θ η")
    a.set_ylabel(f"fraction escaped (|θ/θ* − 1| > {ESCAPE})")
    a.legend(fontsize=8, loc="upper left")
    a.set_title(f"F  Loss of stability: 50% escape within {STEPS2} presentations\n"
                f"at τ_θ η = {V['te_star']:.3f} ({100*(V['te_star']-1):+.1f}% from 1/η)")

    for a_ in ax.flat:
        a_.title.set_fontsize(10)
    fig.suptitle("BCM rule with a sliding threshold: selective fixed points y_k = 1/p_k and their Hopf bound τ_θ* = 1/η",
                 fontsize=13)
    fig.tight_layout()
    out = ROOT / "figures" / "bcm_rule.png"
    fig.savefig(out, dpi=150)
    print(f"Figure written to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    print(f"RNG seed: {SEED} (PCG64, one spawned stream per experiment)")
    t0 = _time.time()
    R = simulate()
    V = validate(R)
    plot(R, V)
    print(f"Runtime {_time.time() - t0:.1f} s")
