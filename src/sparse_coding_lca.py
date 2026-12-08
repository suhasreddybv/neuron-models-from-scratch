"""Sparse coding with a locally competitive algorithm (LCA), and dictionary
learning on synthetic data from a known sparse dictionary.

Model. Sparse coding (Olshausen & Field 1996, 1997) represents a signal
s in R^M as s ~ Phi a with a dictionary Phi in R^{M x K} (unit-norm columns,
K > M) and a sparse coefficient vector a, chosen to minimise the energy

    E(a) = 1/2 ||s - Phi a||^2 + lambda ||a||_1                       (LASSO)

The locally competitive algorithm (Rozell, Johnson, Baraniuk & Olshausen
2008, eqs. 3.1-3.4) computes the minimiser with a network of K leaky
integrator neurons. Neuron m has internal (membrane) state u_m and output
a_m = T_lambda(u_m); it is driven by its feed-forward match b_m = <phi_m, s>
and inhibited by every active neuron in proportion to the overlap of their
dictionary elements:

    tau du/dt = b - u - (Phi^T Phi - I) a,     b = Phi^T s,
    a = T_lambda(u) = sign(u) max(|u| - lambda, 0)       (soft threshold).

With the soft threshold the fixed points of this ODE are exactly the
minimisers of E(a) (Rozell et al. 2008, sec. 3.2): at u* the condition
u* - a* = Phi^T (s - Phi a*) is the subgradient (KKT) condition of the LASSO.

Dictionary learning (Olshausen & Field 1996, 1997). For each mini-batch of
signals the LCA infers a; the dictionary then takes one gradient step on E,

    Phi <- Phi + eta <(s - Phi a) a^T>_batch,

and every column is renormalised to unit length.

Integrator. Forward Euler on the LCA ODE, tau = 10 ms. Validation of the
fixed point: dt = 0.5 ms (dt/tau = 0.05), 4000 ms. Inference during learning:
dt = 1 ms (dt/tau = 0.1), 120 steps (12 tau), from u = 0. Euler keeps the
fixed points of the ODE unchanged, so the converged state is the LASSO
solution independently of dt, provided dt/tau < 2/lambda_max(Phi^T Phi)
(checked: 2/lambda_max = 0.36 for the ground-truth dictionary).

Synthetic data. Ground-truth dictionary Phi* in R^{64 x 128} (2x overcomplete,
8 x 8 "patches"), i.i.d. Gaussian columns normalised to unit length. Each
signal uses k = 5 atoms chosen uniformly without replacement, with
coefficients sign * U(0.5, 1.5), plus Gaussian noise of s.d. 0.01 per pixel.
Fresh signals are drawn for every mini-batch.

Validation (validate()):
1. LCA fixed point vs LASSO solution from an independent solver: cyclic
   coordinate descent (Friedman et al. 2007; written here,
   sweeps until max coefficient change < 1e-13), on 20 signals at each of
   lambda = 0.05, 0.1, 0.2 with the ground-truth dictionary. Asserted:
   relative error ||a_LCA - a_CD|| / ||a_CD|| < 1e-3 for every signal
   (roadmap criterion); same support; KKT violation of the LCA output < 1e-6.
2. Dictionary learning recovers the generating dictionary: fraction of the
   128 true atoms phi*_i with max_j |cos(phi*_i, phi_j)| > 0.95 in the
   learned dictionary. Asserted > 90% (roadmap criterion), at 3 seeds of the
   learning run (different initialisations and data streams). Control: the
   same measure for the initial dictionary (random data samples) must be < 5%.

RNG: NumPy PCG64 seeded with SEED (printed), one spawned stream per
experiment. SciPy is not used; the reference LASSO solver is written here.
"""

from pathlib import Path
import time as _time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------- parameters
SEED = 1996
M, K = 64, 128              # signal dimension (8 x 8), number of atoms
K_ACTIVE = 5                # nonzero coefficients per signal
AMP = (0.5, 1.5)            # |coefficient| ~ U(AMP)
NOISE_SD = 0.01             # additive Gaussian noise per pixel

TAU = 10.0                  # ms, LCA time constant
DT_VAL, T_VAL = 0.5, 4000.0  # ms, fixed-point check
LAMBDAS_VAL = (0.05, 0.1, 0.2)
N_SIG_VAL = 20

DT_LEARN, N_STEPS_LEARN = 1.0, 120   # inference during learning
LAMBDA_LEARN = 0.1
BATCH = 256
N_ITER = 1500
ETA0 = 1.0                  # learning rate, eta = ETA0 / (1 + n / ETA_DECAY)
ETA_DECAY = 1000.0
LEARN_SEEDS = 3
COS_CRIT = 0.95

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- model
def normalise(Phi):
    return Phi / np.linalg.norm(Phi, axis=0, keepdims=True)


def make_dictionary(rng):
    return normalise(rng.standard_normal((M, K)))


def make_signals(rng, Phi, n):
    """n signals (columns) with K_ACTIVE active atoms each; returns S, A_true."""
    A = np.zeros((K, n))
    idx = np.argsort(rng.random((K, n)), axis=0)[:K_ACTIVE]
    amp = rng.uniform(*AMP, (K_ACTIVE, n)) * rng.choice([-1.0, 1.0], (K_ACTIVE, n))
    np.put_along_axis(A, idx, amp, axis=0)
    S = Phi @ A + NOISE_SD * rng.standard_normal((M, n))
    return S, A


def soft(u, lam):
    return np.sign(u) * np.maximum(np.abs(u) - lam, 0.0)


def lca(Phi, S, lam, dt, n_steps, record=None):
    """Forward-Euler LCA for a batch of signals (columns of S).

    tau du/dt = b - u - (G - I) a,  a = soft(u, lam).  Returns a (and, if
    record is an int, the trajectory of a sampled every `record` steps)."""
    b = Phi.T @ S
    G = Phi.T @ Phi - np.eye(Phi.shape[1])
    u = np.zeros_like(b)
    k = dt / TAU
    traj = []
    for n in range(n_steps):
        a = soft(u, lam)
        if record and n % record == 0:
            traj.append(a.copy())
        u += k * (b - u - G @ a)
    a = soft(u, lam)
    if record:
        traj.append(a.copy())
        return a, np.array(traj)
    return a


def lasso_cd(Phi, S, lam, tol=1e-13, max_sweeps=200000):
    """Reference LASSO solver: cyclic coordinate descent, batched over signals.

    Minimises 1/2 ||s - Phi a||^2 + lam ||a||_1 one coordinate at a time:
    a_j <- soft(phi_j^T r + a_j ||phi_j||^2, lam) / ||phi_j||^2."""
    nrm2 = (Phi ** 2).sum(0)
    A = np.zeros((Phi.shape[1], S.shape[1]))
    R = S.copy()
    for sweep in range(max_sweeps):
        dmax = 0.0
        for j in range(Phi.shape[1]):
            c = Phi[:, j] @ R + A[j] * nrm2[j]
            new = soft(c, lam) / nrm2[j]
            d = new - A[j]
            if np.any(d):
                R -= np.outer(Phi[:, j], d)
                A[j] = new
                dmax = max(dmax, np.abs(d).max())
        if dmax < tol:
            return A, sweep + 1
    raise RuntimeError("coordinate descent did not converge")


def energy(Phi, S, A, lam):
    return 0.5 * ((S - Phi @ A) ** 2).sum(0) + lam * np.abs(A).sum(0)


def recovery(Phi_true, Phi):
    """max_j |cos| between each true atom and the learned atoms."""
    C = np.abs(normalise(Phi_true).T @ normalise(Phi))
    return C.max(1), C.argmax(1)


# ---------------------------------------------------------------- simulate
def learn_dictionary(rng, Phi_true, record_every=100):
    S0, _ = make_signals(rng, Phi_true, K)
    Phi = normalise(S0)                      # initialise from data samples
    Phi_init = Phi.copy()
    hist = {"it": [], "frac": [], "mse": [], "l0": []}
    for n in range(N_ITER + 1):
        S, _ = make_signals(rng, Phi_true, BATCH)
        A = lca(Phi, S, LAMBDA_LEARN, DT_LEARN, N_STEPS_LEARN)
        Res = S - Phi @ A
        if n % record_every == 0:
            mc, _ = recovery(Phi_true, Phi)
            hist["it"].append(n)
            hist["frac"].append(np.mean(mc > COS_CRIT))
            hist["mse"].append(np.mean(Res ** 2))
            hist["l0"].append(np.mean((A != 0).sum(0)))
        if n == N_ITER:
            break
        eta = ETA0 / (1.0 + n / ETA_DECAY)
        Phi = normalise(Phi + eta * (Res @ A.T) / BATCH)
    return Phi_init, Phi, {k: np.array(v) for k, v in hist.items()}


def simulate():
    ss = np.random.SeedSequence(SEED)
    s_dict, s_val, *s_learn = ss.spawn(2 + LEARN_SEEDS)
    Phi_true = make_dictionary(np.random.Generator(np.random.PCG64(s_dict)))
    rng_val = np.random.Generator(np.random.PCG64(s_val))
    S_val, A_val_true = make_signals(rng_val, Phi_true, N_SIG_VAL)

    n_val = int(round(T_VAL / DT_VAL))
    rec = 10
    fix = []
    for lam in LAMBDAS_VAL:
        t0 = _time.time()
        a_lca, traj = lca(Phi_true, S_val, lam, DT_VAL, n_val, record=rec)
        t_lca = _time.time() - t0
        t0 = _time.time()
        a_cd, sweeps = lasso_cd(Phi_true, S_val, lam)
        t_cd = _time.time() - t0
        fix.append(dict(lam=lam, a_lca=a_lca, traj=traj, a_cd=a_cd, sweeps=sweeps,
                        t=np.arange(traj.shape[0]) * rec * DT_VAL, t_lca=t_lca, t_cd=t_cd))

    learn = []
    for s in s_learn:
        t0 = _time.time()
        Phi_init, Phi, hist = learn_dictionary(np.random.Generator(np.random.PCG64(s)), Phi_true)
        learn.append(dict(Phi_init=Phi_init, Phi=Phi, hist=hist, runtime=_time.time() - t0))
    return dict(Phi_true=Phi_true, S_val=S_val, A_val_true=A_val_true, fix=fix, learn=learn)


# ---------------------------------------------------------------- validate
def validate(R):
    Phi, S = R["Phi_true"], R["S_val"]
    lmax = np.linalg.eigvalsh(Phi.T @ Phi).max()
    print(f"Euler stability: dt/tau = {DT_VAL / TAU:g} (validation), {DT_LEARN / TAU:g} (learning)"
          f" < 2/lambda_max(Phi^T Phi) = {2 / lmax:.3f}")
    assert DT_LEARN / TAU < 2 / lmax

    V = {"lmax": lmax, "fix": []}
    print("\n1. LCA fixed point vs LASSO by coordinate descent "
          f"({N_SIG_VAL} signals, T = {T_VAL:g} ms, dt = {DT_VAL:g} ms)")
    for F in R["fix"]:
        lam, a, ac = F["lam"], F["a_lca"], F["a_cd"]
        rel = np.linalg.norm(a - ac, axis=0) / np.linalg.norm(ac, axis=0)
        supp_same = np.all((a != 0) == (ac != 0), axis=0)
        g = Phi.T @ (S - Phi @ a)            # LASSO subgradient condition
        act = a != 0
        kkt = max(np.abs(g[act] - lam * np.sign(a[act])).max(),
                  np.max(np.abs(g[~act]) - lam, initial=0.0) if np.any(~act) else 0.0)
        kkt = max(kkt, 0.0)
        dE = np.abs(energy(Phi, S, a, lam) - energy(Phi, S, ac, lam)).max()
        # convergence time: first time rel error < 1e-3 for all signals
        rel_t = (np.linalg.norm(F["traj"] - ac[None], axis=1)
                 / np.linalg.norm(ac, axis=0)[None])
        t_conv = F["t"][np.argmax(np.all(rel_t < 1e-3, axis=1))]
        nnz = (ac != 0).sum(0)
        print(f"   lambda = {lam:<4g}: max rel error {rel.max():.2e} (median {np.median(rel):.2e}); "
              f"supports equal {supp_same.sum()}/{len(rel)}; KKT violation {kkt:.1e}; "
              f"max |dE| {dE:.1e}; active {nnz.min()}-{nnz.max()} (mean {nnz.mean():.1f}); "
              f"rel err < 1e-3 for all by t = {t_conv:g} ms; CD sweeps {F['sweeps']}")
        assert rel.max() < 1e-3, "LCA fixed point differs from LASSO solution"
        assert supp_same.all()
        assert kkt < 1e-6
        V["fix"].append(dict(lam=lam, rel=rel, kkt=kkt, dE=dE, rel_t=rel_t, t_conv=t_conv,
                             nnz=nnz, supp=supp_same.sum()))

    print(f"\n2. Dictionary learning: recovery of the {K} generating atoms "
          f"(|cos| > {COS_CRIT}), {N_ITER} batches of {BATCH}, lambda = {LAMBDA_LEARN}")
    V["learn"] = []
    for i, L in enumerate(R["learn"]):
        mc, _ = recovery(Phi, L["Phi"])
        mc0, _ = recovery(Phi, L["Phi_init"])
        frac, frac0 = np.mean(mc > COS_CRIT), np.mean(mc0 > COS_CRIT)
        mc_rev, _ = recovery(L["Phi"], Phi)   # each learned atom vs truth
        h = L["hist"]
        print(f"   run {i + 1}: recovered {frac * 100:.1f}% ({int(round(frac * K))}/{K}); "
              f"median max|cos| {np.median(mc):.4f}, min {mc.min():.3f}; "
              f"learned atoms matching a true atom {np.mean(mc_rev > COS_CRIT) * 100:.1f}%; "
              f"initial dictionary {frac0 * 100:.1f}% (median {np.median(mc0):.3f}); "
              f"final MSE {h['mse'][-1]:.2e}, mean active {h['l0'][-1]:.2f}; {L['runtime']:.0f} s")
        assert frac > 0.90, "dictionary learning recovered <= 90% of atoms"
        assert frac0 < 0.05
        V["learn"].append(dict(mc=mc, mc0=mc0, frac=frac, frac0=frac0))
    return V


# ---------------------------------------------------------------- plot
def plot(R, V):
    Phi_true = R["Phi_true"]
    fig, ax = plt.subplots(2, 3, figsize=(16, 9.5))

    F = R["fix"][1]
    Vf = V["fix"][1]
    a = ax[0, 0]
    j = 0
    act = np.flatnonzero((F["a_cd"][:, j] != 0) | (np.abs(F["traj"][:, :, j]).max(0) > 0))
    for c, m in enumerate(act):
        a.plot(F["t"], F["traj"][:, m, j], color=f"C{c % 10}", lw=1.2)
        a.axhline(F["a_cd"][m, j], color=f"C{c % 10}", ls="--", lw=0.8)
    a.set_xlim(0, 400)
    a.set_xlabel("time (ms)")
    a.set_ylabel("coefficient a_m")
    a.set_title(f"A  LCA outputs for one signal (λ = {F['lam']:g}); dashed: LASSO by\n"
                f"coordinate descent. {len(act)} neurons ever active, "
                f"{(F['a_cd'][:, j] != 0).sum()} at the solution")

    a = ax[0, 1]
    for c, Vx in enumerate(V["fix"]):
        Fx = R["fix"][c]
        a.semilogy(Fx["t"], Vx["rel_t"], color=f"C{c}", lw=0.5, alpha=0.6)
        a.semilogy([], [], color=f"C{c}", label=f"λ = {Vx['lam']:g}: max {Vx['rel'].max():.1e} at "
                   f"{T_VAL:g} ms")
    a.axhline(1e-3, color="k", ls=":", lw=0.8, label="1e-3 criterion")
    a.set_xlim(0, 1500)
    a.set_ylim(1e-14, 3)
    a.set_xlabel("time (ms)")
    a.set_ylabel("||a_LCA(t) − a_CD|| / ||a_CD||")
    a.legend(fontsize=8)
    a.set_title(f"B  Distance to the LASSO solution, {N_SIG_VAL} signals per λ")

    a = ax[0, 2]
    for c, Fx in enumerate(R["fix"]):
        a.plot(Fx["a_cd"].ravel(), Fx["a_lca"].ravel(), "o", ms=3, color=f"C{c}",
               label=f"λ = {Fx['lam']:g}")
    tr = R["A_val_true"].ravel()
    lim = np.abs(tr).max() * 1.1
    a.plot([-lim, lim], [-lim, lim], "k--", lw=0.7)
    a.set_xlabel("LASSO coefficient (coordinate descent)")
    a.set_ylabel("LCA fixed-point coefficient")
    a.legend(fontsize=8)
    a.set_title(f"C  All {K}×{N_SIG_VAL} coefficients per λ; KKT violation "
                f"≤ {max(v['kkt'] for v in V['fix']):.0e}")

    a = ax[1, 0]
    for i, L in enumerate(R["learn"]):
        h = L["hist"]
        a.plot(h["it"], 100 * h["frac"], color=f"C{i}", lw=1.4, label=f"run {i + 1}")
    a.axhline(90, color="C3", ls=":", lw=0.8, label="90% criterion")
    a.set_xlabel("mini-batch")
    a.set_ylabel(f"true atoms recovered (%, |cos| > {COS_CRIT})")
    a.set_ylim(0, 102)
    a2 = a.twinx()
    h = R["learn"][0]["hist"]
    a2.semilogy(h["it"], h["mse"], color="0.5", lw=1, ls="--")
    a2.set_ylabel("reconstruction MSE, run 1 (dashed)", color="0.4")
    a.legend(fontsize=8, loc="center right")
    a.set_title("D  Dictionary learning: recovered fraction and reconstruction error")

    a = ax[1, 1]
    bins = np.linspace(0, 1, 51)
    L0 = V["learn"][0]
    a.hist(L0["mc0"], bins=bins, color="0.6", alpha=0.8, label=f"initial (data samples): "
           f"{L0['frac0'] * 100:.1f}%")
    for i, Lv in enumerate(V["learn"]):
        a.hist(Lv["mc"], bins=bins, histtype="step", color=f"C{i}", lw=1.5,
               label=f"learned, run {i + 1}: {Lv['frac'] * 100:.1f}%")
    a.axvline(COS_CRIT, color="C3", ls=":", lw=0.8)
    a.set_xlabel("max_j |cos(φ*_i, φ_j)| per true atom")
    a.set_ylabel("number of true atoms")
    a.legend(fontsize=8, loc="upper left")
    a.set_title("E  Best match of each generating atom")

    a = ax[1, 2]
    a.axis("off")
    mc, idx = recovery(Phi_true, R["learn"][0]["Phi"])
    show = np.argsort(mc)[[0, 1, 2, K // 2, -2, -1]][::-1]
    n = len(show)
    for r, i in enumerate(show):
        t = Phi_true[:, i]
        l = R["learn"][0]["Phi"][:, idx[i]]
        l = l * np.sign(t @ l)
        v = np.abs(t).max()
        for c_, img in enumerate((t, l)):
            sub = a.inset_axes([0.05 + 0.48 * c_, 1 - (r + 1) / n + 0.01, 0.4, 1 / n - 0.03])
            sub.imshow(img.reshape(8, 8), cmap="RdBu_r", vmin=-v, vmax=v)
            sub.set_xticks([])
            sub.set_yticks([])
            if c_ == 0:
                sub.set_ylabel(f"|cos| {mc[i]:.3f}", fontsize=7)
    a.set_title("F  True atom (left) and best learned match (right),\nrun 1: two best, the median and the three worst",
                fontsize=10)

    for a_ in ax.flat:
        a_.title.set_fontsize(10)
    fig.suptitle("Sparse coding: LCA (Rozell et al. 2008) converges to the LASSO solution; "
                 "Olshausen–Field learning recovers a known dictionary", fontsize=13)
    fig.tight_layout()
    out = ROOT / "figures" / "sparse_coding_lca.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"\nFigure written to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    print(f"RNG seed: {SEED} (PCG64, one spawned stream per experiment)")
    t0 = _time.time()
    R = simulate()
    V = validate(R)
    plot(R, V)
    print(f"Runtime {_time.time() - t0:.1f} s")
