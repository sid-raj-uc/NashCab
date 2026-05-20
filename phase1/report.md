# Mean-Field Game: Ride-Sharing Driver Repositioning
**MPCS 53810: Algorithmic Game Theory — Project Report**  
University of Chicago, Spring 2026  
Siddharth Raj and Aniket Agrawal

---

## Part 1: Environment and MFG Core Loop

### 1.1 Overview

We model a ride-sharing platform as a **Mean-Field Game (MFG)** on a 7×7 grid of 49 zones. Each driver is a strategic agent who decides at each time step whether to **accept or reject** a randomly offered ride. Drivers do not proactively reposition — their location changes only when they complete a ride.

The goal of Part 1 is to find the **Mean-Field Nash Equilibrium (MFNE)**: a joint policy where no single driver can improve their expected total earnings by unilaterally changing their accept/reject strategy, given that all other drivers follow the equilibrium policy.

We find this via **smoothed fictitious play**:

```
µ^(0)  →  [backward induction]  →  π^(0)  →  [forward simulation]  →  µ^(1)  →  ...
```

At convergence, the distribution µ* is self-consistent: if every driver plays optimally against µ*, they collectively produce exactly µ*.

---

### 1.2 Environment (`env.py`)

#### Grid and Distances

The city is a **7×7 grid** of 49 zones, indexed z = r·7 + c. Travel time and fare depend on the **Manhattan distance**:

```
d(z, z')  =  |r_z − r_z'|  +  |c_z − c_z'|      (max = 12)
```

#### Demand Profile: Gaussian Ride Arrival Rate

At each time step, zone z generates a fixed number of ride requests:

```
X[z]  =  X_max · exp( −((r_z − 3)² + (c_z − 3)²) / (2σ²) )
```

with **X_max = 3.0 rides/step, σ = 2.0**. The center zone (3,3) generates 3.0 rides/step; corner zones generate ≈0.3 rides/step. The per-driver normalized rate is **λ[z] = X[z] / N** with N = 500 drivers.

Three demand profiles are used across experiments:

| Profile | Description | Total rides/step |
|---------|-------------|-----------------|
| Hotspot | Single Gaussian at center (3,3) | 64.2 |
| Uniform | Constant X = 3 everywhere | 147.0 |
| Two-Hotspot | Two Gaussians at (3,3) and (1,5), divided by 2 | 54.7 |

#### Driver Lifecycle

At each time step t, an idle driver at zone z:
- Receives a ride offer (to random destination z' ~ Uniform) with probability **p_offer(z,t) = min(1, λ[z] / µ_idle[z,t])**
- Decides: **ACCEPT** → earn fare, be unavailable for d(z,z') steps, arrive idle at z' at time t+d OR **REJECT** → remain idle at z, try again at t+1

A rejected offer is discarded (memoryless). Fare for a completed ride: **fare(z,z') = fare_rate × d(z,z')**, fare_rate = 0.5.

The p_offer formula captures the supply-demand balance: when λ[z] > µ_idle (demand exceeds supply), every idle driver gets an offer. When supply exceeds demand, only a fraction p_offer = λ/µ get an offer.

---

### 1.3 Inner Loop: Backward Induction (`tabular_rl.py`)

Given a **fixed** mean field µ_idle[z, t], each driver faces a finite-horizon MDP. We solve it exactly with **backward induction** over T = 500 time steps.

#### Terminal Condition and Q-Values

**V(z, T) = 0** for all z. When offered a ride from z to z' at time t:

```
Q_accept(z, z', t)  =  fare_rate · d(z, z')  +  V(z',  min(t + d(z, z'), T))
Q_reject(z, t)      =  V(z,  t + 1)
```

The **cost of accepting a long ride is implicit**: the driver loses d(z,z')−1 additional idle steps, captured by V(z', t+d) vs V(z, t+1).

#### Sigmoid Accept Policy

```
π(z, z', t)  =  sigmoid( (Q_accept − Q_reject) / τ ),    τ = 0.1
```

The smooth policy prevents hard policy swings in the outer loop while closely approximating the greedy threshold at convergence.

#### Bellman Update (vectorized over all z)

```
mean_accept(z, t)  =  (1/(n−1)) · Σ_{z'≠z} π(z, z', t)

p_offer(z, t)  =  min( 1,  λ[z] / µ_idle[z, t] )

V(z, t)  =  p_offer · E_offered  +  (1 − p_offer) · V(z, t+1)

where E_offered  =  (1/(n−1)) Σ_{z'≠z} [ π · Q_acc  +  (1−π) · Q_rej ]
```

Self-rides (z'=z, d=0) are excluded via a mask to avoid the circular reference V(z,t) = V(z,t).

**Complexity:** O(T × n²) = O(500 × 49²) ≈ 1.2M operations; ~0.5s per call.

---

### 1.4 Outer Loop: Fictitious Play (`mfg.py`)

#### Warm Start

Initializing µ_idle = 1/n for all (z, t) causes severe discrepancy at t > 0 — the true idle fraction at t=250 is ~0.68, not 1.0, a 4× error that prevents convergence. We warm-start with a forward simulation under an **always-accept policy**, giving a physically consistent starting distribution.

#### Forward Simulation

Starting from µ_idle[z, 0] = 1/N (uniform), at each step t:

```
f_accept[z, z', t]  =  µ_idle[z, t] · p_offer[z, t] · π[z, z', t] / (n−1)
f_stay[z, t]        =  µ_idle[z, t]  −  Σ_{z'} f_accept[z, z', t]

µ_idle[z,  t+1]  +=  f_stay[z, t]
µ_idle[z', t+d]  +=  f_accept[z, z', t]    (via np.add.at scatter)
```

#### Smoothed Update and Convergence

```
µ^(k+1)  =  α · µ̂^(k+1)  +  (1 − α) · µ^(k),    α = 0.05

Stop when  ‖µ^(k+1) − µ^(k)‖₁  <  ε = 0.01
```

---

### 1.5 Experiments and Results

#### Scenario 1: Single Hotspot

**Converged at iteration 139.**

| Zone type | Time-avg µ_idle | mean_accept (t=0) | p_offer (avg µ) |
|-----------|-----------------|-------------------|-----------------|
| Center (3,3) | 0.0055 (min) | 0.746 (selective) | 1.0 (demand > supply) |
| Mid ring | 0.006 – 0.015 | 0.74 – 0.94 | ~1.0 → <1.0 |
| Edges | 0.0175 (max) | 0.95 – 1.0 | <1.0 |

Key findings:
- **Center**: demand exceeds supply (λ > µ), every idle driver gets an offer, drivers are selective (accept 75% of rides).
- **Edges**: supply exceeds demand, offers are rare, drivers accept everything.
- **mean_accept gradient** from corners (1.0) to center (0.75) captures strategic selectivity: drivers with more frequent future opportunities set higher thresholds.
- Busy fraction: **31.9%**. Approximate **PoA ≈ 1.37** — selfish rejection costs ~27% of social welfare.

#### Scenario 2: Uniform Demand

**Converged at iteration 59.** Total demand (147/step) far exceeds driver capacity. p_offer = 1 everywhere. Equilibrium is perfectly symmetric: µ_idle[z] ≈ 0.0045 ∀z. **PoA ≈ 1.01** — with homogeneous demand and excess supply of rides, selfish behavior is nearly socially optimal because all destinations are equivalent.

#### Scenario 3: Two Hotspots

**Converged at iteration 135.** Two demand peaks at (3,3) and (1,5). Equilibrium concentrates at both hotspots; inland zones accumulate idle drivers. **PoA ≈ 1.40** — two competing hotspots increase strategic selectivity, slightly higher PoA than single hotspot.

#### Convergence Plot

All three scenarios show log-linear L1 decay, confirming geometric convergence at rate ≈ (1−α)^k.

![Convergence](outputs/part1/convergence.png)
![Hotspot µ_idle Heatmap](outputs/part1/heatmap_hotspot.png)
![Hotspot Value Function](outputs/part1/value_hotspot.png)
![Uniform µ_idle Heatmap](outputs/part1/heatmap_uniform.png)

---

### 1.6 Implementation Summary

| Component | File | Key choice |
|-----------|------|------------|
| Grid, distance, demand, fare | `env.py` | Gaussian profile; Manhattan dist; fare_rate=0.5 |
| Inner MDP solve | `tabular_rl.py` | Backward induction (exact, finite-horizon) |
| Policy extraction | `tabular_rl.py` | Sigmoid τ=0.1; diagonal mask for self-rides |
| Warm start | `mfg.py` | Always-accept forward simulation |
| Forward flow simulation | `mfg.py` | `np.add.at` scatter for ride completions |
| Outer loop | `mfg.py` | Smoothed fictitious play α=0.05, ε=0.01 |
| Experiments + plots | `run_part1.py` | 3 demand profiles; convergence + heatmaps |

### 1.7 Design Rationale

**Backward induction vs Q-learning:** With T=500 and n=49, the exact DP is feasible and deterministic. Q-learning adds per-iteration noise that compounds in the outer loop.

**Sigmoid vs greedy policy:** A deterministic threshold policy causes large outer-loop swings. Sigmoid τ=0.1 smooths this while approximating greedy at convergence.

**p_offer = min(1, λ/µ) — discard on reject:** Coupling p_offer to mean_accept (the "pool stays" model) makes the outer-loop map non-contractive, causing oscillation. The memoryless discard model gives a stable fixed-point structure with geometric convergence.

**Warm start:** Without it, the first backward induction uses p_offer values that are off by 3× at mid-horizon time steps, preventing convergence.

---

*Part 2 (Price of Anarchy + Finite-N Validation) and Part 3 (Mechanism Design) to follow.*
