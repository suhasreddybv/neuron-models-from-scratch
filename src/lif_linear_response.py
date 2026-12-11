"""Linear response of the noisy leaky integrate-and-fire neuron to a
sinusoidally modulated mean input.

Model (Brunel & Hakim 1999, Neural Comput. 11, 1621-1671; Brunel, Chance,
Fourcaud & Abbott 2001, Phys. Rev. Lett. 86, 2186-2189), V in mV measured
from rest, t in ms:

    tau dV/dt = -V + mu(t) + sigma sqrt(tau) xi(t),
    mu(t)     = mu_0 + mu_1 cos(omega t),

with xi Gaussian white noise, <xi(t) xi(t')> = delta(t - t'). When V reaches
theta a spike is emitted, V is reset to V_r and held there for tau_ref.
Parameters as in src/noisy_lif.py (Brunel 2000): tau = 20 ms, theta = 20 mV,
V_r = 10 mV, tau_ref = 2 ms; here mu_0 = 18 mV, sigma = 5 mV (noise-driven
firing, stationary rate 19.6 Hz).

To first order in mu_1 the population rate is

    nu(t) = nu_0 + mu_1 |chi(omega)| cos(omega t - arg chi(omega)),

where nu_0 is the Siegert rate and chi is the closed-form linear response
(Brunel & Hakim 1999; Brunel et al. 2001; written with parabolic-cylinder
functions D_a as in Lindner & Schimansky-Geier 2001, Phys. Rev. Lett. 86,
2934, with time in units of tau, w = omega tau, D = sigma^2 / 2):

    chi(w) = nu_0 i w / (sqrt(D) (i w - 1))
             x [D_{iw-1}(x_T) - e^Delta D_{iw-1}(x_R)]
             / [D_{iw}(x_T) - e^Delta e^{i w tau_ref/tau} D_{iw}(x_R)],

    x_T = (mu_0 - theta)/sqrt(D),  x_R = (mu_0 - V_r)/sqrt(D),
    Delta = (x_R^2 - x_T^2)/4.

A positive arg chi is a phase lag of the rate behind the input. Limits:
chi(0) = d nu_0 / d mu_0 (slope of the Siegert curve), and for w >> 1

    chi(w) -> sqrt(2) nu_0 / (sigma sqrt(w)) e^{i pi/4},

the 1/sqrt(f) decay with a 45 degree lag that white-noise input produces
(Brunel et al. 2001).

Stimulus. Eight frequencies f = 1 ... 1000 Hz, N_PER neurons each, all
integrated together. The modulation depth is set per frequency so that the
predicted rate modulation is MOD = 15% of nu_0: mu_1(f) = MOD nu_0 / |chi(f)|
(0.79 mV at 1 Hz, 5.8 mV at 1000 Hz). The rate modulation is measured by
projecting the spike trains on the stimulus frequency,

    chi_sim = 2 / (mu_1 N T) sum_k e^{i omega t_k},

over spikes in [T_SKIP, T_SKIP + T_MEAS]; f T_MEAS is an integer for every f.
The standard error is from the spread of the per-neuron sums.

Integrator: the exact Gaussian transition of the free OU process over each
step with mu held at its value at the middle of the step,
V' = mu + (V - mu) e^(-h/tau) + sigma sqrt((1 - e^(-2h/tau))/2) N, plus a
Brownian-bridge test for threshold crossings inside a step (spike with
probability exp(-2 (theta - V)(theta - V') tau / (sigma^2 h)) if both end
points are below theta); dt = 0.04 ms (25 steps per period at 1000 Hz).
Refractory periods end inside a step and the rest of that step is
integrated. Same scheme as the validated white-noise runs of
src/noisy_lif.py, with a time-dependent mu.

Validation (validate()):

1. Closed form vs reference. The parabolic-cylinder expression, evaluated
   with mpmath, must reduce to the slope of the Siegert formula as w -> 0
   (relative difference < 1e-6, f = 1e-7 Hz), and its high-frequency limit
   must approach sqrt(2) nu_0 / (sigma sqrt(w)) (within 1% at 10 kHz).
2. Stationary rate. The time-averaged simulated rate at each frequency must
   be within 3% of the Siegert rate.
3. Linear response (roadmap: within 10% across 1-1000 Hz). At every
   frequency |chi_sim / chi - 1| < 0.10; this bounds both the amplitude
   error (< 10%) and the phase error (< 0.10 rad).
4. 1/sqrt(f) decay (roadmap). The log-log slope of |chi_sim| between 300
   and 1000 Hz must be -0.5 +- 0.1.

RNG: NumPy PCG64 seeded with SEED (printed). scipy and mpmath are used only
for validation (Siegert quadrature, parabolic-cylinder functions).
"""

from pathlib import Path
import time as _time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.special import erfcx
import mpmath

FIGURES = Path(__file__).resolve().parent.parent / "figures"

# ---------------------------------------------------------------- parameters
TAU = 20.0           # ms, membrane time constant
THETA = 20.0         # mV, threshold (from rest)
V_R = 10.0           # mV, reset
TAU_REF = 2.0        # ms, absolute refractory period
MU0 = 18.0           # mV, mean input
SIGMA = 5.0          # mV, noise amplitude
SEED = 2001

FREQS = np.array([1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 600.0, 1000.0])   # Hz
MOD = 0.15           # predicted rate modulation / nu_0
N_PER = 10000        # neurons per frequency
DT = 0.04            # ms
T_SKIP = 200.0       # ms, discarded transient (10 tau)
T_MEAS = 2000.0      # ms, analysis window
N_BINS = 25          # phase bins (= steps per period at 1000 Hz, avoids aliasing)

CHI_TOL = 0.10       # roadmap: within 10%
RATE_TOL = 0.03
SLOPE_TOL = 0.10
HF_BAND = (300.0, 1000.0)
LIM_TOL = 1e-6
F_LIM = 1e-7       # Hz, frequency used for the w -> 0 limit
ASYM_TOL = 0.01


# ------------------------------------------------------------ closed forms
def siegert_rate(mu, sigma=SIGMA):
    """Stationary rate in Hz (Siegert formula, Brunel 2000)."""
    I = quad(lambda u: erfcx(-u), (V_R - mu) / sigma, (THETA - mu) / sigma, limit=200)[0]
    return 1000.0 / (TAU_REF + TAU * np.sqrt(np.pi) * I)


def chi_theory(f, mu=MU0, sigma=SIGMA):
    """Linear response chi(f) in Hz/mV (complex; arg > 0 is a lag)."""
    mpmath.mp.dps = 30
    nu0 = siegert_rate(mu, sigma)
    sd = sigma / np.sqrt(2.0)
    xT, xR = (mu - THETA) / sd, (mu - V_R) / sd
    eD = mpmath.exp((xR ** 2 - xT ** 2) / 4.0)
    out = []
    for fi in np.atleast_1d(f):
        a = 1j * mpmath.mpf(2.0 * np.pi * fi * TAU / 1000.0)
        num = mpmath.pcfd(a - 1, xT) - eD * mpmath.pcfd(a - 1, xR)
        den = mpmath.pcfd(a, xT) - eD * mpmath.exp(a * TAU_REF / TAU) * mpmath.pcfd(a, xR)
        out.append(complex(nu0 * a / (sd * (a - 1)) * num / den))
    return np.array(out)


def chi_asymptote(f, mu=MU0, sigma=SIGMA):
    w = 2.0 * np.pi * np.asarray(f) * TAU / 1000.0
    return np.sqrt(2.0) * siegert_rate(mu, sigma) / (sigma * np.sqrt(w)) * np.exp(1j * np.pi / 4)


# ------------------------------------------------------------ model
def run(freqs, mu1, n_per, rng, dt=DT, t_skip=T_SKIP, t_meas=T_MEAS, rec_t=0.0, rec_i=0):
    """Integrate n_per LIF neurons per frequency. Returns per-neuron
    projections sum_k e^{i omega t_k}, spike counts and cycle histograms."""
    G = len(freqs)
    n = G * n_per
    grp = np.repeat(np.arange(G), n_per)
    om = np.repeat(2.0 * np.pi * np.asarray(freqs) / 1000.0, n_per)   # rad/ms
    m1 = np.repeat(np.asarray(mu1), n_per)
    fr = np.repeat(np.asarray(freqs) / 1000.0, n_per)                  # 1/ms
    V = rng.uniform(V_R, THETA, n)       # spread initial states
    ref = np.zeros(n)
    D = SIGMA ** 2 / TAU
    proj = np.zeros(n, complex)
    cnt = np.zeros(n)
    hist = np.zeros((G, N_BINS))
    n_steps = int(round((t_skip + t_meas) / dt))
    n_rec = int(round(rec_t / dt))
    trace = np.zeros(n_rec)
    spk_rec = []
    for i in range(n_steps):
        t = i * dt
        h = np.clip(dt - ref, 0.0, dt)
        ref = np.maximum(ref - dt, 0.0)
        mu = MU0 + m1 * np.cos(om * (t + 0.5 * dt))
        a = np.exp(-h / TAU)
        Vn = mu + (V - mu) * a + SIGMA * np.sqrt(0.5 * (1.0 - a * a)) * rng.standard_normal(n)
        active = h > 0.0
        direct = active & (Vn >= THETA)
        t0 = t + dt - h
        with np.errstate(divide="ignore", invalid="ignore"):
            ts = t0 + h * (THETA - V) / np.where(direct, Vn - V, 1.0)
            p = np.exp(-2.0 * (THETA - V) * (THETA - Vn) / (D * h))
        bcross = active & ~direct & (rng.random(n) < p)
        ts = np.where(bcross, t0 + 0.5 * h, ts)
        spike = direct | bcross
        V = np.where(active, Vn, V)
        if spike.any():
            idx = np.flatnonzero(spike)
            tk = ts[idx]
            V[idx] = V_R
            ref[idx] = TAU_REF - (t + dt - tk)
            if i < n_rec and spike[rec_i]:
                spk_rec.append(ts[rec_i])
            win = (tk >= t_skip) & (tk < t_skip + t_meas)
            j, tk = idx[win], tk[win]
            proj[j] += np.exp(1j * om[j] * tk)
            cnt[j] += 1.0
            ph = np.floor(((fr[j] * tk) % 1.0) * N_BINS).astype(int) % N_BINS
            np.add.at(hist, (grp[j], ph), 1.0)
        if i < n_rec:
            trace[i] = V[rec_i]
    return dict(proj=proj, cnt=cnt, hist=hist, grp=grp, trace=trace, spk_rec=spk_rec)


# ------------------------------------------------------------ simulate
def simulate():
    print(f"SEED = {SEED}")
    t0 = _time.time()
    R = {}
    R["nu0"] = siegert_rate(MU0)
    R["chi_th"] = chi_theory(FREQS)
    R["mu1"] = MOD * R["nu0"] / np.abs(R["chi_th"])
    print(f"  closed form: {_time.time() - t0:.1f} s; nu_0 = {R['nu0']:.4f} Hz")
    print("  mu_1 (mV): " + ", ".join(f"{f:g} Hz {m:.3f}" for f, m in zip(FREQS, R["mu1"])))
    rng = np.random.default_rng(SEED)
    t1 = _time.time()
    r = run(FREQS, R["mu1"], N_PER, rng, rec_t=500.0,
            rec_i=list(FREQS).index(10.0) * N_PER)   # one 10 Hz neuron
    print(f"  simulation: {_time.time() - t1:.1f} s ({len(FREQS) * N_PER} neurons,"
          f" {(T_SKIP + T_MEAS) / 1000:.1f} s at dt = {DT} ms)")
    T = T_MEAS / 1000.0
    rows = []
    for g, f in enumerate(FREQS):
        sel = r["grp"] == g
        z = 2.0 * r["proj"][sel] / (T * R["mu1"][g])        # per-neuron chi estimates
        chi = z.mean()
        se = np.sqrt((np.abs(z - chi) ** 2).sum() / (z.size - 1) / z.size)
        rate = r["cnt"][sel].mean() / T
        rows.append(dict(f=f, chi=chi, se=se, rate=rate, chi_th=R["chi_th"][g],
                         mu1=R["mu1"][g], hist=r["hist"][g]))
    R["rows"] = rows
    R["trace"], R["spk_rec"] = r["trace"], r["spk_rec"]
    print(f"  total simulate(): {_time.time() - t0:.1f} s")
    return R


# ------------------------------------------------------------ validate
def validate(R):
    nu0 = R["nu0"]
    print("\n1. Closed form: limits")
    h = 1e-4
    slope = (siegert_rate(MU0 + h) - siegert_rate(MU0 - h)) / (2 * h)
    c0 = chi_theory([F_LIM])[0]
    e_lim = abs(c0 / slope - 1.0)
    print(f"   chi({F_LIM:g} Hz) = {c0.real:.8f} {c0.imag:+.2e}i Hz/mV vs d nu_0/d mu_0 = {slope:.8f}"
          f" (rel. diff {e_lim:.2e})")
    c_hf = chi_theory([1e4])[0]
    a_hf = chi_asymptote(1e4)
    e_asym = abs(c_hf / a_hf - 1.0)
    print(f"   chi(10 kHz) = {abs(c_hf):.5f} Hz/mV at {np.degrees(np.angle(c_hf)):.2f} deg vs"
          f" asymptote {abs(a_hf):.5f} at 45 deg (|ratio - 1| = {e_asym:.4f})")
    R["lim"] = (slope, c0, e_lim, c_hf, a_hf, e_asym)

    print(f"\n2-3. Simulation vs closed form (nu_0 = {nu0:.3f} Hz)")
    print("      f    mu1   rate  rate err% |  |chi| sim     theory  amp err%"
          " | lag sim  theory (deg) | |chi_sim/chi - 1|    z")
    for r in R["rows"]:
        r["rate_err"] = r["rate"] / nu0 - 1.0
        r["amp_err"] = abs(r["chi"]) / abs(r["chi_th"]) - 1.0
        r["ph_err"] = np.angle(r["chi"] / r["chi_th"])
        r["cerr"] = abs(r["chi"] / r["chi_th"] - 1.0)
        r["z"] = abs(r["chi"] - r["chi_th"]) / r["se"]
        print(f"   {r['f']:6g} {r['mu1']:6.3f} {r['rate']:6.3f} {r['rate_err'] * 100:+6.2f}  |"
              f" {abs(r['chi']):6.4f}+-{r['se']:.4f} {abs(r['chi_th']):7.4f} {r['amp_err'] * 100:+7.2f}"
              f"  | {np.degrees(np.angle(r['chi'])):6.2f} {np.degrees(np.angle(r['chi_th'])):7.2f}"
              f"      | {r['cerr']:.4f}  {r['z']:5.2f}")
    cerr = np.array([r["cerr"] for r in R["rows"]])
    print(f"   max |chi_sim/chi - 1| = {cerr.max():.4f}, max |amplitude error| ="
          f" {max(abs(r['amp_err']) for r in R['rows']) * 100:.2f}%, max |phase error| ="
          f" {max(abs(r['ph_err']) for r in R['rows']):.4f} rad")

    print("\n4. High-frequency decay")
    hf = [r for r in R["rows"] if HF_BAND[0] <= r["f"] <= HF_BAND[1]]
    lf = np.log([r["f"] for r in hf])
    s_sim = np.polyfit(lf, np.log([abs(r["chi"]) for r in hf]), 1)[0]
    s_th = np.polyfit(lf, np.log([abs(r["chi_th"]) for r in hf]), 1)[0]
    print(f"   log-log slope of |chi| over {HF_BAND[0]:g}-{HF_BAND[1]:g} Hz: simulation {s_sim:.3f},"
          f" closed form {s_th:.3f} (1/sqrt(f): -0.5)")
    R["slopes"] = (s_sim, s_th)

    assert e_lim < LIM_TOL, f"chi(0) differs from Siegert slope by {e_lim:.2e}"
    assert e_asym < ASYM_TOL, f"chi(10 kHz) differs from asymptote by {e_asym:.4f}"
    for r in R["rows"]:
        assert abs(r["rate_err"]) < RATE_TOL, f"mean rate off Siegert by {r['rate_err'] * 100:.2f}% at {r['f']} Hz"
        assert r["cerr"] < CHI_TOL, f"chi off closed form by {r['cerr']:.3f} at {r['f']} Hz"
    assert abs(s_sim + 0.5) < SLOPE_TOL, f"high-frequency slope {s_sim:.3f} not -0.5 +- {SLOPE_TOL}"
    print("\nAll assertions passed.")


# ------------------------------------------------------------ plot
def plot(R):
    rows = R["rows"]
    nu0 = R["nu0"]
    fig, ax = plt.subplots(2, 3, figsize=(16, 9.5))

    # (a) example trace at 10 Hz
    a = ax[0, 0]
    g10 = list(FREQS).index(10.0)
    t = np.arange(R["trace"].size) * DT
    a.plot(t, R["trace"], color="k", lw=0.5, label="V, one neuron")
    a.plot(t, MU0 + R["mu1"][g10] * np.cos(2 * np.pi * 10.0 / 1000.0 * (t + 0.5 * DT)),
           color="tab:red", lw=1.2, label=f"$\\mu(t)$, $\\mu_1$ = {R['mu1'][g10]:.2f} mV")
    for ts in R["spk_rec"]:
        a.plot([ts, ts], [THETA, THETA + 6], color="k", lw=0.8)
    a.axhline(THETA, color="grey", ls=":", lw=0.8)
    a.set_xlabel("t (ms)")
    a.set_ylabel("V (mV from rest)")
    a.set_title(f"10 Hz modulation, $\\mu_0$ = {MU0:g} mV, $\\sigma$ = {SIGMA:g} mV")
    a.legend(fontsize=8, loc="lower right")

    # (b) cycle histograms
    a = ax[0, 1]
    ph = (np.arange(N_BINS) + 0.5) / N_BINS
    phf = np.linspace(0, 1, 200)
    for f, col in ((10.0, "tab:blue"), (100.0, "tab:green"), (1000.0, "tab:orange")):
        r = rows[list(FREQS).index(f)]
        rate = r["hist"] / (N_PER * T_MEAS / 1000.0 / N_BINS)
        a.step(ph, rate, where="mid", color=col, lw=1.2, label=f"{f:g} Hz simulation")
        a.plot(phf, nu0 + r["mu1"] * np.abs(r["chi_th"]) * np.cos(2 * np.pi * phf - np.angle(r["chi_th"])),
               color=col, ls="--", lw=1.2)
    a.plot(phf, nu0 + 0.15 * nu0 * np.cos(2 * np.pi * phf), color="grey", lw=0.8, ls=":",
           label="input phase (scaled)")
    a.set_xlabel("phase of the input cycle")
    a.set_ylabel("rate (Hz)")
    a.set_title("Cycle histograms (steps) vs linear response (dashed)")
    a.legend(fontsize=8, loc="lower left")

    ff = np.logspace(-0.3, 3.6, 120)
    cth = chi_theory(ff)
    fs = np.array([r["f"] for r in rows])
    cs = np.array([r["chi"] for r in rows])
    se = np.array([r["se"] for r in rows])

    # (c) gain
    a = ax[0, 2]
    a.loglog(ff, np.abs(cth), color="k", lw=1.5, label="closed form (parabolic-cylinder)")
    a.loglog(ff, np.abs(chi_asymptote(ff)), color="tab:purple", ls="--", lw=1,
             label="$\\sqrt{2}\\,\\nu_0 / (\\sigma\\sqrt{\\omega\\tau})$")
    a.axhline(R["lim"][0], color="tab:grey", ls=":", lw=1, label="$d\\nu_0/d\\mu_0$ (Siegert)")
    a.errorbar(fs, np.abs(cs), yerr=2 * se, fmt="o", color="tab:red", mfc="white", ms=6,
               label="simulation ($\\pm$2 SE)")
    a.set_xlabel("f (Hz)")
    a.set_ylabel("|$\\chi$| (Hz/mV)")
    a.set_ylim(0.1, 6)
    s_sim, s_th = R["slopes"]
    a.set_title(f"Gain; slope 300–1000 Hz: sim {s_sim:.3f}, theory {s_th:.3f}")
    a.legend(fontsize=8, loc="lower left")

    # (d) phase
    a = ax[1, 0]
    a.semilogx(ff, np.degrees(np.angle(cth)), color="k", lw=1.5, label="closed form")
    a.errorbar(fs, np.degrees(np.angle(cs)), yerr=np.degrees(2 * se / np.abs(cs)), fmt="o",
               color="tab:red", mfc="white", ms=6, label="simulation")
    a.axhline(45, color="tab:purple", ls="--", lw=1, label="45° (high-frequency limit)")
    a.set_xlabel("f (Hz)")
    a.set_ylabel("phase lag of rate (deg)")
    a.set_title("Phase")
    a.legend(fontsize=8, loc="upper left")

    # (e) error
    a = ax[1, 1]
    a.semilogx(fs, [r["cerr"] for r in rows], "o-", color="tab:red", label="$|\\chi_{sim}/\\chi - 1|$")
    a.semilogx(fs, [abs(r["amp_err"]) for r in rows], "s--", color="tab:blue", ms=4, label="|amplitude error|")
    a.semilogx(fs, [abs(r["ph_err"]) for r in rows], "^--", color="tab:green", ms=4, label="|phase error| (rad)")
    a.semilogx(fs, [2 * r["se"] / abs(r["chi_th"]) for r in rows], color="grey", lw=0.8, ls=":",
               label="2 SE / |$\\chi$|")
    a.axhline(CHI_TOL, color="k", ls="--", lw=1, label="tolerance 0.10")
    a.set_xlabel("f (Hz)")
    a.set_ylabel("error")
    a.set_ylim(0, 0.12)
    a.set_title("Simulation vs closed form")
    a.legend(fontsize=8, loc="upper left")

    # (f) stationary rate and stimulus
    a = ax[1, 2]
    a.semilogx(fs, [r["rate"] for r in rows], "o", color="tab:red", mfc="white", label="mean rate, simulation")
    a.axhline(nu0, color="k", lw=1.2, label=f"Siegert {nu0:.2f} Hz")
    a.set_xlabel("f (Hz)")
    a.set_ylabel("mean rate (Hz)")
    a.set_ylim(nu0 * 0.9, nu0 * 1.1)
    a2 = a.twinx()
    a2.semilogx(fs, R["mu1"], "s:", color="tab:blue", ms=4, label="$\\mu_1$ (right axis)")
    a2.set_ylabel("$\\mu_1$ (mV)", color="tab:blue")
    a.set_title(f"Mean rate; $\\mu_1$ set for {MOD * 100:.0f}% predicted modulation")
    h1, l1 = a.get_legend_handles_labels()
    h2, l2 = a2.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")

    fig.suptitle("Linear response of the noisy LIF to sinusoidal input (Brunel, Chance, Fourcaud & Abbott 2001)")
    fig.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    out = FIGURES / "lif_linear_response.png"
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


if __name__ == "__main__":
    t0 = _time.time()
    R = simulate()
    try:
        validate(R)
    finally:
        plot(R)
    print(f"total runtime {_time.time() - t0:.1f} s")
