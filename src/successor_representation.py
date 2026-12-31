"""Successor representation learned by temporal-difference learning
(Dayan 1993; Stachenfeld, Botvinick & Gershman 2017).

Model. An agent performs a random walk on an open rectangular arena of
NX x NY = 11 x 7 grid states, s = y NX + x. On every step it picks one of
the four compass moves with probability 1/4; a move into the outer wall (or,
in the barrier arena, through the barrier) leaves it where it is. The
one-step transition matrix P is therefore symmetric and doubly stochastic,
P = I - L/4, with L the combinatorial Laplacian of the grid graph.

The successor representation (SR) is the expected discounted future
occupancy (Dayan 1993),

    M(s, s') = E[ sum_{t >= 0} gamma^t 1(s_t = s') | s_0 = s ] ,

so in matrix form M = sum_t gamma^t P^t = (I - gamma P)^(-1). It is learned
from experienced transitions s -> s' by the TD(0) rule

    M(s, :) <- M(s, :) + alpha_t [ e_s + gamma M(s', :) - M(s, :) ] ,

with e_s the one-hot row of the current state. Column M(:, s') is the
"place field" of state s' in the sense of Stachenfeld et al. (2017).

Learning protocol (choices made here; neither paper was re-read for this
implementation). B = 2000 independent walkers start at uniformly random
states (the stationary distribution) and move in parallel; at each step the
TD errors of all walkers in the same state are averaged and applied once,
with the step size alpha_t = A0 / (1 + t / T0), A0 = 1, T0 = 200 steps.
The reported estimate is the Polyak-Ruppert average of the iterates over
the second half of T = 20 000 steps (4e7 transitions, ~5.2e5 per state);
the last iterate is reported as well. gamma = 0.9. M starts at 0.

Integrator. None: the model is a discrete-time stochastic map, one TD
update per step, in floating point.

Closed forms used for validation (derived here).
(a) M = (I - gamma P)^(-1), computed with numpy.linalg.inv and checked
    against scipy.linalg.solve.
(b) Eigenfunctions. The Laplacian of the NX x NY grid graph is the
    Kronecker sum of two path-graph Laplacians, whose eigenvectors with
    reflecting (Neumann) ends are cos(pi k (x + 1/2) / NX), eigenvalue
    2 - 2 cos(pi k / NX). Hence the eigenvectors of P and of M are

        phi_kl(x, y) = cos(pi k (x + 1/2) / NX) cos(pi l (y + 1/2) / NY),

    lambda_kl = [2 - 2 cos(pi k/NX)] + [2 - 2 cos(pi l/NY)], and the SR
    eigenvalue is 1 / (1 - gamma (1 - lambda_kl / 4)). With NX = 11 and
    NY = 7 the leading eight are non-degenerate, so each eigenvector is
    defined up to sign.

Validation:
(1) Roadmap: TD-learned M vs (I - gamma P)^(-1), max |M_hat - M| / max M
    < 1e-2. Elementwise relative error and the Frobenius error are printed.
(2) Roadmap: the leading eight eigenvectors of the symmetrised learned SR
    (M_hat + M_hat^T)/2 vs phi_kl, |cosine| > 0.99; the eigenvalues vs the
    closed form (printed, tolerance 2%). The closed-form M is checked
    against phi_kl to 1e-10 first.
(3) Barrier (qualitative, roadmap): a wall between columns x = 5 and 6 for
    y >= 2 (gap at y = 0, 1). The TD-learned SR is checked against its own
    closed form (same 1e-2 criterion), and the fraction of the place field
    of a state beside the wall that lies on the far side is printed for the
    open and barrier arenas.

RNG: NumPy PCG64 seeded with SEED (printed); one spawned stream per arena.
"""

from pathlib import Path
import time as _time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import linalg as sla            # validation only (reference solve)

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "figures"

# ---------------------------------------------------------------------------
# Parameters
SEED = 1993
NX, NY = 11, 7
S = NX * NY
GAMMA = 0.9
N_WALKERS = 2000
T_STEPS = 20_000
A0 = 1.0
T0 = 200.0
N_CHECK = 40                       # learning-curve checkpoints
K_EIG = 8                          # leading eigenvectors compared
WALL_X = 5                         # wall between x = 5 and x = 6 ...
WALL_Y_MIN = 2                     # ... for y >= 2
FIELD_STATE = (5, 4)               # state beside the wall whose place field is shown

# Tolerances
SR_TOL = 1e-2                      # roadmap: max |M_hat - M| / max M
COS_TOL = 0.99                     # roadmap: |cosine| of eigenvectors
EIGVAL_TOL = 0.02                  # relative, SR eigenvalues
EXACT_TOL = 1e-10                  # closed-form M vs analytic eigenfunctions


# ---------------------------------------------------------------------------
# Model
def idx(x, y):
    return y * NX + x


def blocked_barrier(x, y, X, Y):
    """True if the move (x, y) -> (X, Y) crosses the barrier."""
    return y == Y and y >= WALL_Y_MIN and {x, X} == {WALL_X, WALL_X + 1}


def transition_matrix(barrier=False):
    P = np.zeros((S, S))
    for y in range(NY):
        for x in range(NX):
            s = idx(x, y)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                X, Y = x + dx, y + dy
                ok = 0 <= X < NX and 0 <= Y < NY and not (barrier and blocked_barrier(x, y, X, Y))
                if ok:
                    P[s, idx(X, Y)] += 0.25
                else:
                    P[s, s] += 0.25
    return P


def td_sr(P, rng, n_steps=T_STEPS, n_walkers=N_WALKERS):
    """Parallel-walker TD(0) learning of the SR. Returns the Polyak average over
    the second half, the last iterate, and checkpoint snapshots."""
    cum = np.cumsum(P, axis=1)
    cum[:, -1] = 1.0
    eye = np.eye(S)
    M = np.zeros((S, S))
    M_avg = np.zeros((S, S))
    n_avg = 0
    s = rng.integers(0, S, n_walkers)
    checks = np.unique(np.round(np.logspace(1, np.log10(n_steps), N_CHECK)).astype(int))
    snaps_last, snaps_avg, visits = [], [], np.zeros(S)
    half = n_steps // 2
    for t in range(n_steps):
        u = rng.random(n_walkers)
        sp = (u[:, None] > cum[s]).sum(axis=1)
        delta = eye[s] + GAMMA * M[sp] - M[s]
        acc = np.zeros((S, S))
        np.add.at(acc, s, delta)
        cnt = np.bincount(s, minlength=S)
        visits += cnt
        M += (A0 / (1.0 + t / T0)) * acc / np.maximum(cnt, 1)[:, None]
        s = sp
        if t >= half:
            M_avg += M
            n_avg += 1
        if t + 1 in checks:
            snaps_last.append(M.copy())
            snaps_avg.append(M_avg / n_avg if n_avg else None)
    return dict(M_avg=M_avg / n_avg, M_last=M, checks=checks, snaps_last=snaps_last,
                snaps_avg=snaps_avg, visits=visits)


def simulate():
    rng0 = np.random.Generator(np.random.PCG64(SEED))
    r_open, r_bar = rng0.spawn(2)
    out = {}
    for name, barrier, r in (("open", False, r_open), ("barrier", True, r_bar)):
        P = transition_matrix(barrier)
        t0 = _time.time()
        res = td_sr(P, r)
        res["P"] = P
        res["time"] = _time.time() - t0
        out[name] = res
    return out


# ---------------------------------------------------------------------------
# Closed forms (validation)
def sr_closed(P):
    return np.linalg.inv(np.eye(S) - GAMMA * P)


def analytic_modes():
    """Products of cosines and SR eigenvalues, sorted by decreasing SR eigenvalue."""
    xs = np.arange(NX)
    ys = np.arange(NY)
    modes = []
    for k in range(NX):
        for l in range(NY):
            lam = (2 - 2 * np.cos(np.pi * k / NX)) + (2 - 2 * np.cos(np.pi * l / NY))
            phi = np.outer(np.cos(np.pi * l * (ys + 0.5) / NY),
                           np.cos(np.pi * k * (xs + 0.5) / NX)).ravel()   # index y*NX + x
            phi /= np.linalg.norm(phi)
            modes.append((1.0 / (1.0 - GAMMA * (1.0 - lam / 4.0)), k, l, phi))
    modes.sort(key=lambda m: -m[0])
    return modes


def rel_err(Mh, M):
    return np.max(np.abs(Mh - M)) / np.max(M)


def far_fraction(field):
    """Fraction of a place field (column of M, reshaped NY x NX) at x > WALL_X."""
    f = field.reshape(NY, NX)
    return f[:, WALL_X + 1:].sum() / f.sum()


# ---------------------------------------------------------------------------
# Validation
def validate():
    t0 = _time.time()
    print(f"Seed {SEED}; {NX} x {NY} arena ({S} states), gamma = {GAMMA}, {N_WALKERS} walkers x "
          f"{T_STEPS} steps = {N_WALKERS*T_STEPS:.1e} transitions, alpha_t = {A0}/(1 + t/{T0:.0f})")
    sim = simulate()
    op, br = sim["open"], sim["barrier"]
    M = sr_closed(op["P"])
    M_ref = sla.solve(np.eye(S) - GAMMA * op["P"], np.eye(S))
    print(f"   closed form: inv vs scipy solve max diff {np.max(np.abs(M - M_ref)):.1e}; "
          f"row sums {M.sum(1).min():.12f}-{M.sum(1).max():.12f} (1/(1-gamma) = {1/(1-GAMMA):g})")
    print(f"   visits per state {op['visits'].min():.0f}-{op['visits'].max():.0f}; "
          f"TD runtime {op['time']:.1f} s (open), {br['time']:.1f} s (barrier)")

    # (1) SR matrix
    Mh = op["M_avg"]
    e_avg = rel_err(Mh, M)
    e_last = rel_err(op["M_last"], M)
    big = M > 0.01 * M.max()
    e_elem = np.max(np.abs(Mh - M)[big] / M[big])
    e_fro = np.linalg.norm(Mh - M) / np.linalg.norm(M)
    print("\n1. TD-learned SR vs (I - gamma P)^-1")
    print(f"   max M = {M.max():.4f}, min M = {M.min():.2e}")
    print(f"   Polyak average: max |M_hat - M| / max M = {e_avg:.2e} (tolerance {SR_TOL:g}); "
          f"Frobenius {e_fro:.2e}")
    print(f"   last iterate:   max |M_hat - M| / max M = {e_last:.2e}")
    print(f"   elementwise relative error, entries > 1% of max ({big.sum()} of {S*S}): "
          f"max {e_elem:.2e} (not asserted)")
    print(f"   max asymmetry of M_hat: {np.max(np.abs(Mh - Mh.T)):.2e}")

    # (2) eigenvectors
    modes = analytic_modes()
    exact_err = max(np.max(np.abs(M @ m[3] - m[0] * m[3])) for m in modes)
    ev, V = np.linalg.eigh(0.5 * (Mh + Mh.T))
    order = np.argsort(ev)[::-1]
    ev, V = ev[order], V[:, order]
    cosines, ev_rel = [], []
    print("\n2. Leading eigenvectors of the learned SR vs cos(pi k (x+1/2)/NX) cos(pi l (y+1/2)/NY)")
    print(f"   closed-form M times phi_kl vs eigenvalue times phi_kl, all {S} modes: "
          f"max {exact_err:.1e} (tolerance {EXACT_TOL:g})")
    for i in range(K_EIG):
        mu, k, l, phi = modes[i]
        c = abs(V[:, i] @ phi)
        r = ev[i] / mu - 1
        cosines.append(c); ev_rel.append(r)
        print(f"   mode {i}: (k, l) = ({k}, {l}), SR eigenvalue {ev[i]:.4f} vs {mu:.4f} "
              f"({r*100:+.3f}%), |cosine| = {c:.6f}")
    gaps = [modes[i][0] - modes[i + 1][0] for i in range(K_EIG)]
    print(f"   smallest closed-form gap among the leading {K_EIG + 1}: {min(gaps):.3f}; "
          f"spectral norm of M_hat - M: {np.linalg.norm(Mh - M, 2):.3f}")
    cmin = min(cosines)

    # (3) barrier
    Mb = sr_closed(br["P"])
    eb = rel_err(br["M_avg"], Mb)
    s0 = idx(*FIELD_STATE)
    f_open_td, f_open = far_fraction(Mh[:, s0]), far_fraction(M[:, s0])
    f_bar_td, f_bar = far_fraction(br["M_avg"][:, s0]), far_fraction(Mb[:, s0])
    print(f"\n3. Barrier between x = {WALL_X} and {WALL_X+1} for y >= {WALL_Y_MIN}")
    print(f"   TD-learned SR vs its closed form: max |M_hat - M| / max M = {eb:.2e} "
          f"(tolerance {SR_TOL:g})")
    print(f"   place field of state {FIELD_STATE}: fraction beyond the wall "
          f"{f_open_td:.4f} (TD) / {f_open:.4f} (closed) open, "
          f"{f_bar_td:.4f} / {f_bar:.4f} with barrier")

    print(f"\nSummary: SR max error {e_avg:.2e} of max M (last iterate {e_last:.2e}); "
          f"min |cosine| over {K_EIG} leading eigenvectors {cmin:.5f}; max eigenvalue error "
          f"{max(abs(r) for r in ev_rel)*100:.3f}%; barrier SR error {eb:.2e}; far-side field "
          f"{f_open:.3f} -> {f_bar:.3f}")
    print(f"Runtime {(_time.time()-t0):.1f} s")

    assert np.max(np.abs(M - M_ref)) < EXACT_TOL, "closed-form inverse inconsistent"
    assert exact_err < EXACT_TOL, "closed-form SR does not have the cosine eigenvectors"
    assert e_avg < SR_TOL, f"TD-learned SR off by {e_avg:.2e} of max"
    assert cmin > COS_TOL, f"eigenvector cosine {cmin:.4f} below {COS_TOL}"
    assert max(abs(r) for r in ev_rel) < EIGVAL_TOL, "SR eigenvalues off"
    assert eb < SR_TOL, f"barrier SR off by {eb:.2e} of max"
    assert f_bar < f_open, "barrier did not reduce the far-side place field"
    print("All successor-representation checks passed.")
    return dict(sim=sim, M=M, Mb=Mb, modes=modes, V=V, ev=ev, cosines=cosines,
                e_avg=e_avg, eb=eb, s0=s0, fr=(f_open, f_bar))


# ---------------------------------------------------------------------------
# Figure
def montage(rows, gap=1):
    """Tile a list of rows of NY x NX images into one array separated by NaN."""
    nr, nc = len(rows), len(rows[0])
    out = np.full((nr * (NY + gap) - gap, nc * (NX + gap) - gap), np.nan)
    for i, row in enumerate(rows):
        for j, im in enumerate(row):
            out[i * (NY + gap):i * (NY + gap) + NY, j * (NX + gap):j * (NX + gap) + NX] = im
    return out


def plot(res):
    sim, M, Mb = res["sim"], res["M"], res["Mb"]
    op, br = sim["open"], sim["barrier"]
    s0 = res["s0"]
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))

    a = ax[0, 0]
    fo = op["M_avg"][:, s0].reshape(NY, NX)
    fb = br["M_avg"][:, s0].reshape(NY, NX)
    im = a.imshow(montage([[fo, fb]]), cmap="viridis", origin="lower")
    for j, ref in enumerate((M[:, s0], Mb[:, s0])):
        a.contour(np.arange(NX) + j * (NX + 1), np.arange(NY), ref.reshape(NY, NX),
                  levels=[0.05, 0.1, 0.2, 0.5], colors="w", linewidths=0.6)
    xw = (NX + 1) + WALL_X + 0.5
    a.plot([xw, xw], [WALL_Y_MIN - 0.5, NY - 0.5], color="r", lw=3)
    a.plot(FIELD_STATE[0], FIELD_STATE[1], "r+", ms=8)
    a.plot(FIELD_STATE[0] + NX + 1, FIELD_STATE[1], "r+", ms=8)
    f_open, f_bar = res["fr"]
    a.set(xticks=[], yticks=[])
    a.set_title(f"Place field M(:, s₀), open | barrier (red): TD (colour),\n"
                f"closed form (contours); far-side share {f_open:.2f} → {f_bar:.2f}", fontsize=10)
    fig.colorbar(im, ax=a, fraction=0.025, pad=0.02)

    a = ax[0, 1]
    n_per_state = op["checks"] * N_WALKERS / S
    e_last = [rel_err(m, M) for m in op["snaps_last"]]
    e_avg = [rel_err(m, M) if m is not None else np.nan for m in op["snaps_avg"]]
    a.loglog(n_per_state, e_last, "o-", ms=3, label="last iterate")
    a.loglog(n_per_state, e_avg, "s-", ms=3, label="Polyak average (2nd half)")
    ref = e_last[-1] * np.sqrt(n_per_state[-1] / n_per_state)
    a.loglog(n_per_state, ref, "k:", lw=1, label="∝ n^(−1/2)")
    a.axhline(SR_TOL, color="r", ls="--", label="tolerance 10⁻²")
    a.set(xlabel="transitions per state", ylabel="max |M̂ − M| / max M",
          title="TD convergence to (I − γP)⁻¹")
    a.legend(fontsize=7)

    a = ax[0, 2]
    a.loglog(M.ravel(), op["M_avg"].ravel(), ".", ms=2, alpha=0.5)
    lim = [M.min() * 0.5, M.max() * 1.5]
    a.loglog(lim, lim, "k-", lw=0.8)
    a.set(xlabel="closed form M(s, s′)", ylabel="TD-learned M̂(s, s′)",
          title=f"All {S*S} entries, max error {res['e_avg']:.1e} of max M")

    a = ax[1, 0]
    rows_l, rows_a = [], []
    for i in range(K_EIG):
        phi = res["modes"][i][3]
        v = res["V"][:, i] * np.sign(res["V"][:, i] @ phi)
        rows_l.append(v.reshape(NY, NX)); rows_a.append(phi.reshape(NY, NX))
    mont = montage([rows_a[4:], rows_l[4:], rows_a[:4], rows_l[:4]])   # origin="lower": top row first
    vmax = np.nanmax(np.abs(mont))
    a.imshow(mont, cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower")
    a.set(xticks=[], yticks=[])
    a.set_title("Leading 8 eigenvectors: learned (rows 1, 3 from top)\n"
                f"vs products of cosines (rows 2, 4); min |cosine| {min(res['cosines']):.5f}",
                fontsize=10)

    a = ax[1, 1]
    mu = np.array([m[0] for m in res["modes"]])
    ev_full = np.sort(np.linalg.eigvalsh(0.5 * (op["M_avg"] + op["M_avg"].T)))[::-1]
    a.plot(np.arange(S), mu, "k-", lw=2, alpha=0.4, label="1/(1 − γ(1 − λ_kl/4))")
    a.plot(np.arange(S), ev_full, ".", ms=4, color="C1", label="learned SR")
    a.set(yscale="log", xlabel="mode rank", ylabel="SR eigenvalue", title="SR spectrum")
    a.legend(fontsize=7, loc="lower left")
    ins = a.inset_axes([0.45, 0.45, 0.5, 0.45])
    ins.bar(np.arange(K_EIG), 1 - np.array(res["cosines"]), color="C0")
    ins.set_yscale("log"); ins.set_title("1 − |cosine|, leading 8", fontsize=7)
    ins.tick_params(labelsize=6)

    a = ax[1, 2]
    # leading non-constant eigenvectors of the barrier SR (closed form)
    evb, Vb = np.linalg.eigh(Mb)
    Vb = Vb[:, np.argsort(evb)[::-1]]
    mont = montage([[Vb[:, i].reshape(NY, NX) for i in (1, 2)],
                    [res["modes"][i][3].reshape(NY, NX) for i in (1, 2)]])
    vmax = np.nanmax(np.abs(mont))
    a.imshow(mont, cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower")
    for j in range(2):
        xw = j * (NX + 1) + WALL_X + 0.5
        a.plot([xw, xw], [NY + 1 + WALL_Y_MIN - 0.5, 2 * NY + 0.5], color="k", lw=3)
    a.set(xticks=[], yticks=[], title="Eigenvectors 2–3 of the closed-form SR:\nbarrier arena (top, wall in black) vs open (bottom)")

    fig.suptitle("Successor representation learned by TD (Dayan 1993; Stachenfeld et al. 2017)")
    fig.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    out = FIGURES / "successor_representation.png"
    fig.savefig(out, dpi=150)
    print(f"Figure written to {out}")


if __name__ == "__main__":
    res = validate()
    plot(res)
