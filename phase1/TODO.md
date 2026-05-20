# AGT Project TODO: Mean-Field Game Approximation with Deep RL

**Course:** MPCS 53810 — Algorithmic Game Theory, Spring 2026  
**Team:** Siddharth Raj & Aniket Agrawal

---

## Phase 0: Research & Groundwork (Weeks 3–4)

- [ ] Read Lasry & Lions (2007) — MFG theoretical foundations
- [ ] Read Huang et al. (2006) — MFG foundations (alternate formulation)
- [ ] Read Yang et al. (ICML 2018) — Mean Field MARL
- [ ] Read Perrin et al. (NeurIPS 2020) — Fictitious play convergence for MFGs
- [ ] Read Guo et al. (NeurIPS 2019) — Learning in MFGs
- [ ] Write up a 1-page summary of the MFG fixed-point formulation and how fictitious play applies
- [x] Agree on reward function `r(s, a, µ)` — `demand[s'] / (1 + β·µ[s']) - move_cost·(a≠stay)`, β=5, move_cost=0.05
- [x] Set up shared repo, dependency management (numpy, scipy, matplotlib, etc.)

---

## Part 1: Environment and MFG Core Loop (Weeks 3–4) ✅ COMPLETE

### Environment
- [x] Implement 7×7 grid world with adjacency graph (4-connectivity)  → `env.py`
- [x] Define per-zone passenger demand rates `λ_z^t` (static for Part 1)
- [x] Implement driver state/action space: stay or move to adjacent zone (5 actions)
- [x] Implement reward function `r(s, a, µ)` with congestion structure
- [x] Implement mean-field state `µ_t ∈ Δ(S)` — population distribution over 49 zones
- [ ] Write unit tests: verify adjacency graph, reward monotonicity in congestion, distribution normalization

### Inner Loop (Value Iteration — replaced tabular Q-learning)
> Note: switched from Q-learning to exact value iteration (`tabular_rl.py`). With only 49 states
> the DP converges in ~50 sweeps and is deterministic, eliminating noise that caused outer-loop oscillation.
- [x] Implement value iteration for single-agent MDP given fixed `µ`
- [x] Softmax policy extraction with temperature τ=0.1 (prevents deterministic snap-to-hotspot oscillation)
- [x] Greedy policy extraction for final equilibrium visualization

### Fictitious Play Outer Loop
- [x] Stationary distribution via power iteration on stochastic transition matrix → `mfg.py`
- [x] Smoothing: `µ^(k+1) = α·µ̂^(k+1) + (1-α)·µ^(k)`, α=0.1
- [x] Convergence check: `‖µ^(k+1) - µ^(k)‖_1 < ε=1e-5`

### Deliverables — Part 1
- [x] **Convergence plot** `outputs/part1/convergence.png` — clean log-linear decay; uniform converges in 44 iters, hotspot in 87
- [x] **Sanity check** — uniform demand → MFNE max deviation from 1/49 = 0.004 < 0.01 ✅
- [x] **Heatmap** `outputs/part1/heatmap_hotspot.png` — bell-shaped equilibrium centered on cross-shaped hotspot
- [x] **Policy arrow plots** `outputs/part1/policy_*.png` — hotspot scenario shows inward flow with stay at hotspot zones

---

## Part 2: Price of Anarchy & Finite-N Validation (Weeks 7–8)

### Social Optimum via Linear Program
- [ ] Formulate LP: maximize total passenger pickups subject to flow conservation constraints
- [ ] Implement LP (scipy.optimize.linprog or PuLP/cvxpy)
- [ ] Solve LP for all three demand profiles:
  - [ ] Uniform demand
  - [ ] Single hotspot (one zone with high demand)
  - [ ] Time-varying commuter pattern (AM peak → downtown, PM peak → suburbs)
- [ ] Compute `W_opt` for each profile

### PoA Measurement
- [ ] Compute `W_MFNE` for each demand profile from Part 1 results
- [ ] Compute `PoA = W_opt / W_MFNE` for each profile
- [ ] Build PoA summary table (3 demand profiles × PoA value)

### Finite-N Simulation
- [ ] Implement N-player simulator: N agents each independently follow `π*`
- [ ] Run for N ∈ {20, 50, 100, 200, 500}
- [ ] Measure total variation: `TV(empirical µ_N, µ*)` for each N — expect → 0
- [ ] Measure exploitability: max reward gain from unilateral deviation for each N — expect O(1/√N)
- [ ] Plot: log-log exploitability vs. N

### Baselines
- [ ] Implement random policy baseline
- [ ] Implement greedy myopic baseline (move to highest demand/supply ratio neighbor)
- [ ] Implement N independent Q-learners (no mean-field abstraction)
- [ ] Run all baselines on all demand profiles
- [ ] Build comparison table: MFG vs. baselines on total welfare and convergence speed

### Deliverables — Part 2
- [ ] PoA table (3 demand profiles)
- [ ] Log-log exploitability vs. N plot (verify O(1/√N) decay)
- [ ] Comparison table: MFG vs. 3 baselines

---

## Part 3: Mechanism Design & Extensions (Weeks 9–10)

### Subsidy Mechanism
- [ ] Design zone-based subsidy structure: `σ_z^t` added to driver reward → `r̃ = r + σ_a^t`
- [ ] Define platform budget constraint B
- [ ] Re-run MFG loop with subsidized rewards for varying B values
- [ ] Choose a reasonable set of B values (e.g., 5–6 points from 0 to "unconstrained")

### Analysis
- [ ] Plot: PoA vs. budget B curve (expect diminishing returns)
- [ ] Characterize optimal subsidy allocation: which zones/time steps receive subsidies?
- [ ] Compare learned subsidy to Pigouvian pricing: compute marginal externality per zone and check alignment

### Extension (if time permits)
- [ ] Upgrade inner-loop solver from tabular Q to DQN
- [ ] State features: `φ(s, µ) = [one-hot(s), µ, λ^t, t/T]`
- [ ] Test DQN on larger grid (e.g., 10×10 or 15×15)
- [ ] Compare DQN vs. tabular convergence speed and equilibrium quality

### Deliverables — Part 3
- [ ] PoA vs. budget plot
- [ ] Subsidy heatmap (zone × time visualization)
- [ ] Final written report (synthesizing all 3 parts)

---

## Week 10: Write-Up & Presentation

- [ ] Draft report outline (intro, MFG setup, algorithm, results per part, conclusion)
- [ ] Write Part 1 section (environment, convergence, heatmaps)
- [ ] Write Part 2 section (PoA table, finite-N analysis, baselines)
- [ ] Write Part 3 section (mechanism design, subsidy analysis, extension if done)
- [ ] Polish all figures (consistent colormap, axis labels, captions)
- [ ] Prepare presentation slides (10–15 min target)
- [ ] Rehearse presentation

---

## Open Questions / Decisions Needed

- [ ] Exact form of `r(s, a, µ)`: e.g., `λ_z / (1 + β·µ(z))` minus movement cost?
- [ ] Movement cost: penalize zone transitions?
- [x] Is demand `λ_z^t` static for Part 1 and time-varying only in Part 2? → Yes, static in Part 1
- [x] Choice of `α` (smoothing) and `ε` (convergence threshold) → α=0.1, ε=1e-5 worked well
- [ ] How to define "social welfare" `W`: total pickups? total revenue? average driver utility?
- [ ] Budget B for subsidy: set as % of total unsubsidized revenue?

---

## Progress Tracker

| Part | Status | Owner |
|------|--------|-------|
| Phase 0: Research | In progress | Both |
| Part 1: Environment | **Done** | — |
| Part 1: Value iteration inner loop | **Done** | — |
| Part 1: Fictitious play outer loop | **Done** | — |
| Part 2: LP social optimum | Not started | — |
| Part 2: PoA measurement | Not started | — |
| Part 2: Finite-N simulation | Not started | — |
| Part 2: Baselines | Not started | — |
| Part 3: Subsidy mechanism | Not started | — |
| Part 3: Analysis | Not started | — |
| Part 3: DQN extension | Not started | — |
| Write-up & slides | Not started | Both |
