# Roadmap

One model per day, in roughly increasing order of difficulty. An automated job picks the first unchecked item, implements it under `src/`, validates it, writes a figure to `figures/`, adds a README section, and ticks the box here in the same commit. Every model follows [CONVENTIONS.md](CONVENTIONS.md): NumPy from the equations, and at least one check against something other than its own plot.

Edit this file freely: reorder, remove, or add rows. The job always takes the first unchecked row. Lines starting with `>` under an item are notes to the implementer.

## Tier 1 — Single-neuron point models

- [x] Leaky integrate-and-fire (`src/leaky_integrate_and_fire.py`)
- [x] Hodgkin–Huxley, squid axon (`src/hodgkin_huxley.py`)
- [x] FitzHugh–Nagumo (`src/fitzhugh_nagumo.py`)
  > Validate: nullclines and fixed point from the equations; Hopf bifurcation current found by sweep agrees with the linearised Jacobian prediction.
- [x] Quadratic integrate-and-fire and the theta neuron (`src/quadratic_if_theta.py`)
  > Validate: f–I curve against the closed-form rate of the theta neuron; show the two models are equivalent under the change of variables.
- [x] Izhikevich (2003) simple model (`src/izhikevich.py`)
  > Validate: reproduce the regular-spiking, intrinsically-bursting, chattering and fast-spiking regimes with the published parameter sets; compare firing rates with the paper's figure.
- [x] Exponential integrate-and-fire (EIF) (`src/exponential_if.py`)
  > Validate: rheobase against the analytical value from the nullcline; spike-initiation sharpness vs ΔT.
- [x] Adaptive exponential integrate-and-fire (AdEx) (`src/adex.py`)
  > Validate: reproduce at least four firing patterns from Naud et al. (2008) with their parameter table; spike-frequency adaptation index.
- [x] Morris–Lecar (`src/morris_lecar.py`)
  > Validate: class I vs class II excitability from the two published parameter sets; onset frequency near 0 Hz (class I) vs finite (class II).
- [x] Hindmarsh–Rose (`src/hindmarsh_rose.py`)
  > Validate: bursting vs tonic regimes as a function of I; inter-burst interval vs slow-variable time constant r.
- [x] Connor–Stevens (HH + A-type K current) (`src/connor_stevens.py`)
  > Validate: class I f–I curve (continuous from 0 Hz) vs HH class II; compare with Dayan & Abbott fig. 6.1.

## Tier 2 — Biophysics and numerics

- [x] HH with a proper integrator: RK4 and `solve_ivp` vs forward Euler (`src/hh_integrators.py`)
  > Validate: order-of-convergence plot (error vs dt on log–log axes) showing slope ≈ 1 for Euler and ≈ 4 for RK4; this also closes the "Forward Euler only" limitation in the README.
- [x] HH with temperature dependence (Q10) (`src/hh_temperature.py`)
  > Validate: spike width and rate vs temperature 6–20 °C; compare with the 1952 paper's statement that rates scale by Q10 ≈ 3.
- [x] Stochastic ion channels: Markov-chain Na/K channels (Gillespie or binomial) and the Fox–Lu diffusion approximation (`src/stochastic_channels.py`)
  > Validate: as channel number N → large, the stochastic model converges to deterministic HH; spontaneous firing rate vs N.
- [x] Wang–Buzsáki fast-spiking interneuron (`src/wang_buzsaki.py`)
  > Validate: f–I curve reaches the paper's ~400 Hz; action potential width.
- [x] Noisy LIF: Ornstein–Uhlenbeck input and the diffusion approximation (`src/noisy_lif.py`)
  > Validate: firing rate against the Siegert formula; CV of inter-spike intervals vs μ/σ.
- [x] Passive cable: analytical steady-state attenuation and a compartmental solver (`src/passive_cable.py`)
  > Validate: simulated steady-state voltage along a finite cable vs the closed-form cosh solution; electrotonic length.
- [x] Two-compartment Pinsky–Rinzel CA3 pyramidal model (`src/pinsky_rinzel.py`)
  > Validate: bursting vs regular firing as a function of the coupling conductance g_c, as in the 1994 paper.
- [x] Multi-compartment Traub-style neuron with active dendrites (`src/traub_multicompartment.py`)
  > Validate: back-propagating action potential attenuation; compare with the two-compartment result.

## Tier 3 — Synapses and plasticity

- [x] Conductance-based synapses: AMPA, NMDA (Mg block) and GABA-A as exponential / alpha / bi-exponential kinetics (`src/conductance_synapses.py`)
  > Validate: NMDA I–V curve shows the Jahr–Stevens magnesium block; PSP shape vs analytical alpha function.
- [x] Short-term plasticity: Tsodyks–Markram depression and facilitation (`src/short_term_plasticity.py`)
  > Validate: steady-state PSP amplitude vs frequency against the closed-form expression.
- [x] Spike-timing-dependent plasticity (pair-based STDP) (`src/stdp_pair.py`)
  > Validate: reproduce the Bi & Poo (1998) window; weight distribution after Poisson input.
- [x] Rate-based Hebbian learning: Oja's rule recovers the first principal component (`src/oja_rule.py`)
  > Validate: learned weight vector vs the top eigenvector of the input covariance (cosine similarity > 0.99).
- [x] Triplet STDP (Pfister & Gerstner) and frequency dependence (`src/triplet_stdp.py`)
  > Validate: reproduce the frequency-dependent plasticity curve from Sjöström et al. (2001) qualitatively.

## Tier 4 — Networks and population models

- [x] Wilson–Cowan excitatory–inhibitory population model (`src/wilson_cowan.py`)
  > Validate: oscillation frequency vs linearised prediction at the Hopf point; phase plane with nullclines.
- [x] Hopfield network (`src/hopfield_network.py`)
  > Validate: storage capacity ≈ 0.138 N; overlap vs number of stored patterns.
- [x] Brunel (2000) sparsely connected E/I LIF network (`src/brunel_network.py`)
  > Validate: reproduce the asynchronous-irregular and synchronous-regular regimes from the phase diagram; population rate vs mean-field prediction.
- [x] Ring attractor (continuous attractor for head direction) (`src/ring_attractor.py`)
  > Validate: bump stability; drift speed vs asymmetric input matches integration of velocity.
- [x] Balanced network (van Vreeswijk & Sompolinsky) (`src/balanced_network.py`)
  > Validate: firing rates scale as predicted when input is increased; CV ≈ 1.
- [x] Liquid state machine / LIF reservoir on a simple temporal task (`src/liquid_state_machine.py`)
  > Validate: readout accuracy above chance with a held-out set; compare with a shuffled-label control.
- [x] Kuramoto oscillators with a neural phase-response curve (`src/kuramoto_prc.py`)
  > Validate: synchronisation transition at the analytical critical coupling K_c = 2/(πg(0)).

## Tier 5 — Models of cognition and data

- [x] Drift-diffusion model of decision making (`src/drift_diffusion.py`)
  > Validate: simulated accuracy and mean RT against the closed-form expressions for the pure DDM.
- [x] Leaky competing accumulator (Usher–McClelland) (`src/leaky_competing_accumulator.py`)
  > Validate: reduces to the DDM in the appropriate limit.
- [x] Reduced Jansen–Rit neural mass model of EEG (`src/jansen_rit.py`)
  > Validate: alpha-band peak in the power spectrum for the default parameters; bifurcation vs input rate.
- [x] Simple spiking model of a Parkinsonian basal-ganglia loop (STN–GPe beta oscillations, Terman et al. 2002) (`src/stn_gpe_network.py`)
  > Validate: beta-band oscillation emerges when striatal inhibition of GPe is raised; disappears at baseline.

## Tier 6 — Harder extensions

- [x] Propagating action potential on an active HH cable (`src/hh_cable_propagation.py`)
  > Validate: conduction velocity converges under dx/dt refinement and matches Hodgkin & Huxley's (1952) computed 18.8 m/s for the 238 µm squid axon within 10%; velocity scales as √(diameter) (log–log slope 0.5 ± 0.05).
- [x] Poisson GLM of a spiking neuron fitted by maximum likelihood (Pillow et al. 2008) (`src/poisson_glm.py`)
  > Validate: stimulus and post-spike filters recovered from spikes simulated by a known GLM (correlation > 0.95); held-out log-likelihood beats a homogeneous-Poisson control; time-rescaling KS test passes.
- [x] Random rate network and the transition to chaos (Sompolinsky, Crisanti & Sommers 1988) (`src/rate_chaos.py`)
  > Validate: largest Lyapunov exponent crosses zero at g = 1 (within 0.1 for N ≥ 1000); for g > 1 the autocorrelation matches the dynamic mean-field (classical particle in a potential) solution.
- [x] Fokker–Planck population density for LIF neurons (Brunel & Hakim 1999) (`src/lif_fokker_planck.py`)
  > Validate: stationary density and firing rate match the Siegert closed form; finite-difference PDE solution matches a large direct LIF population simulation after a step in input (rate transient within 5%).
- [x] Reduced Wong–Wang (2006) attractor model of perceptual decisions (`src/wong_wang_decision.py`)
  > Validate: fixed points and saddle from the two-variable mean-field equations agree with simulation; psychometric and chronometric curves vs coherence qualitatively match Wong & Wang fig. 4 (Weibull threshold reported).

## Tier 7 — Further extensions

- [x] Amari (1977) neural field: stationary bumps and travelling fronts (`src/amari_neural_field.py`)
  > Validate: bump width from simulation of the 1-D field with Heaviside firing rate matches Amari's existence condition W(a) = h (within 2%); stability of the wide vs narrow bump as predicted by the sign of w(a); front speed matches the closed-form travelling-wave speed for an exponential kernel within 5%.
- [x] Calcium-based synaptic plasticity (Graupner & Brunel 2012) (`src/calcium_plasticity.py`)
  > Validate: time spent above the potentiation and depression thresholds computed from simulated calcium matches the closed-form expressions for pre/post pairs; reproduce the STDP curve of their fig. 2 (DP parameter set) and the frequency dependence of pairing protocols qualitatively.
- [x] FORCE learning in a chaotic rate network (Sussillo & Abbott 2009) (`src/force_learning.py`)
  > Validate: recursive-least-squares training of the readout reproduces a periodic target (sum of sinusoids) with test-phase normalised MSE < 0.05 after training stops; untrained network with g = 1.5 is chaotic (positive largest Lyapunov exponent, consistent with `src/rate_chaos.py`).
- [x] Efficient balanced spike coding network (Boerlin, Machens & Denève 2013) (`src/spike_coding_network.py`)
  > Validate: the spike-based readout tracks the target linear dynamical system x' = Ax + c with RMS error that falls as ~1/N (log–log slope −1 ± 0.2) at fixed total rate; individual neurons fire irregularly (CV > 0.8) while the readout stays precise.
- [x] Grid cells from a continuous attractor network (Burak & Fiete 2009) (`src/grid_cells_attractor.py`)
  > Validate: grid period of the population pattern matches the wavelength of the most unstable Fourier mode of the connectivity kernel (within 5%); path integration along a simulated random trajectory keeps position error below one grid period over 60 s in the periodic network.

## Tier 8 — Theory and learning extensions

- [x] Sparse coding with a locally competitive algorithm (Olshausen & Field 1996; Rozell et al. 2008) (`src/sparse_coding_lca.py`)
  > Validate: LCA fixed point with soft thresholding matches the LASSO solution from an independent coordinate-descent solver (relative error < 1e-3); dictionary learning on synthetic data generated from a known sparse dictionary recovers > 90% of ground-truth atoms (|cosine| > 0.95).
- [x] Phase reduction of a limit-cycle neuron via the adjoint method (Ermentrout & Kopell 1991; Brown, Moehlis & Holmes 2004) (`src/phase_reduction_adjoint.py`)
  > Validate: infinitesimal PRC of HH (or Morris–Lecar) from the adjoint equation matches the PRC measured by direct small-pulse perturbation (normalised RMS error < 5%); phase-locked states of two weakly coupled cells predicted from the odd part of the interaction function H agree with simulated phase differences.
- [x] Tempotron learning rule (Gütig & Sompolinsky 2006) (`src/tempotron.py`)
  > Validate: LIF tempotron with N = 500 afferents classifies random spike-pattern sets perfectly below capacity; capacity α_c (patterns per synapse at 50% failure to converge) is within 20% of the paper's reported value for τ_m = 15 ms, τ_s = 3.75 ms (their fig. 3).
- [x] Linear response of the noisy LIF to sinusoidal input (Brunel, Chance, Fourcaud & Abbott 2001) (`src/lif_linear_response.py`)
  > Validate: amplitude and phase of the firing-rate modulation from a large direct simulation match the closed-form linear response (parabolic-cylinder functions) within 10% across 1–1000 Hz; high-frequency amplitude decays as 1/√f for white-noise input.
- [x] Synfire chain propagation of pulse packets (Diesmann, Gewaltig & Aertsen 1999) (`src/synfire_chain.py`)
  > Validate: the (a, σ) state-space flow of pulse packets through 10 groups of 100 LIF neurons shows an attracting fixed point and a separatrix as in their fig. 3; the fixed-point spread σ* is within 25% of the published ~0.5 ms and the separatrix lies between the published bounds of activity.

## Tier 9 — Mean-field theory, coding and reinforcement

- [x] Exact mean-field firing-rate equations for QIF networks (Montbrió, Pazó & Roxin 2015) (`src/qif_mean_field.py`)
  > Validate: the two-variable (r, v) equations reproduce the population rate of a direct simulation of N ≥ 10 000 all-to-all QIF neurons with Lorentzian-distributed η after a step in input (rate time course within 5% RMS); fixed points and the bistable region in the (η̄, J) plane agree with the closed-form saddle-node boundary within 2%.
- [x] Ring model of orientation tuning (Ben-Yishai, Bar-Or & Sompolinsky 1995) (`src/ring_orientation_tuning.py`)
  > Validate: tuning width of the stationary bump in the marginal (broad-tuning) regime matches the closed-form self-consistent width from the paper within 3%; the transition from the homogeneous to the marginal phase occurs at the analytical J₂ = 2 (sweep within 0.1); contrast invariance of tuning width.
- [x] PING gamma oscillations in an E–I network of spiking neurons (Börgers & Kopell 2003) (`src/ping_gamma.py`)
  > Validate: the oscillation period scales with the decay time of inhibition as predicted by the release-from-inhibition estimate T ≈ τ_I ln(g_IE/ g*) (relative error < 10% across τ_I = 5–20 ms); the E-cell suppression regime appears when external drive to I-cells is raised, as in their phase diagram.
- [x] Probabilistic population codes and optimal cue combination (Ma, Beck, Latham & Pouget 2006) (`src/probabilistic_population_codes.py`)
  > Validate: summing Poisson population activities from two cues yields a decoded posterior whose variance matches 1/(1/σ₁² + 1/σ₂²) within 5%; the maximum-likelihood decoder's variance reaches the Cramér–Rao bound (1/Fisher information) for large populations.
- [x] Temporal-difference learning and dopamine prediction errors (Schultz, Dayan & Montague 1997) (`src/td_dopamine.py`)
  > Validate: learned state values converge to the closed-form discounted return for a tapped-delay-line (complete serial compound) stimulus representation (max error < 1e-3); the prediction-error peak transfers from reward to the conditioned stimulus during learning and a dip appears at the omitted-reward time.

## Tier 10 — Learning rules, system identification and memory

- [x] BCM rule with a sliding modification threshold (Bienenstock, Cooper & Munro 1982; Intrator & Cooper 1992) (`src/bcm_rule.py`)
  > Validate: for inputs drawn from K linearly independent patterns, the learned weight vector converges to one of the closed-form selective fixed points (response to one pattern = 1/p_k-scaled value, zero to the rest; relative error < 1%); the threshold θ_M tracks E[y²] and the selective state loses stability when τ_θ exceeds the linear-stability bound derived from the averaged equations (sweep within 10%).
- [x] Spike-triggered average and covariance identification of an LNP neuron (Schwartz, Pillow, Rust & Simoncelli 2006) (`src/sta_stc_lnp.py`)
  > Validate: STA and the significant STC eigenvectors recover the ground-truth filter subspace of a simulated two-filter LNP model (largest principal angle < 10° with 10⁵ spikes); eigenvalues outside the shuffled-spike null band are exactly the planted ones; the recovered subspace error falls as ~1/√(spike count) (log–log slope −0.5 ± 0.1).
- [x] Successor representation learned by TD (Dayan 1993; Stachenfeld, Botvinick & Gershman 2017) (`src/successor_representation.py`)
  > Validate: the TD-learned SR matrix under a random-walk policy on a grid converges to the closed form (I − γP)⁻¹ (max relative error < 1e-2); its leading eigenvectors match the analytic graph-Laplacian eigenfunctions (products of cosines) of the open arena (|cosine| > 0.99); place-field reshaping around a barrier is shown qualitatively.
- [x] Perceptron capacity of a sign-constrained Purkinje cell (Gardner 1988; Brunel, Hakim, Isope, Nadal & Barbour 2004) (`src/sign_constrained_perceptron.py`)
  > Validate: the perceptron learning rule's success probability vs α = P/N gives the Cover capacity α_c = 2 for unconstrained weights and α_c = 1 for non-negative weights at coding level f = 0.5 (each within 10% at N ≥ 200, feasibility cross-checked with a linear-programming solver); at capacity about half the excitatory synapses are silent (zero weight), as predicted by Brunel et al. (2004).
- [x] Synaptic theory of working memory via short-term facilitation (Mongillo, Barak & Tsodyks 2008) (`src/synaptic_working_memory.py`)
  > Validate: the reduced rate model with Tsodyks–Markram depression and facilitation has fixed points and a limit cycle (population spikes) that agree with a direct integration of the mean-field equations by `solve_ivp`; in the spiking LIF network the inter-population-spike interval scales with τ_D as predicted by the reduced model (within 15%), and the memory is reactivated by a non-specific read-out pulse after a silent delay shorter than ~τ_F.

## Renewal note

The GitHub token used by the daily job is a fine-grained PAT scoped to this repository. Check its expiry on github.com → Settings → Developer settings; the job will fail at `git push` once it lapses.
