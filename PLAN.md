# Implementation Plan & Mathematical Framework
**MPCS 53810 — AGT Project**  
Siddharth Raj & Aniket Agrawal

---

## 0. Design Decisions

| Decision | Choice | Reason |
|----------|--------|--------|
| Demand model | 2D Gaussian decay from center | Smooth hotspot; parametric |
| Ride destination | Uniform over all zones | Simple; driver cannot control it |
| Fare | fare_rate × d(z, z') | Linear in ride length |
| Travel time | d_manhattan(z, z') time units | 1 unit per zone |
| Driver action | Accept or reject the offered ride | No active repositioning |
| Repositioning | None — drivers only move by accepting rides | Keeps model clean |
| Time horizon | T = 500 discrete steps | Finite; total reward = sum of fares |
| Inner solver | Backward induction (finite-horizon DP) | Exact; 49×500 state space |
| Policy type | Sigmoid (smooth binary) over accept/reject | Prevents oscillation in outer loop |
| Mean field | Time-varying µ_idle[z, t] | Drivers blocked during rides |

---

## 1. Environment

### 1.1 Grid

7×7 grid. Zones z ∈ Z = {0, ..., 48}, row-major: z = r·7 + c.

**Manhattan distance:**
```
d(z, z') = |r_z − r_{z'}| + |c_z − c_{z'}|
```
Max distance: 12. We precompute the full 49×49 distance matrix.

**Average ride distance from zone z** (used in expected fare computation):
```
avg_dist[z] = (1/49) · Σ_{z' ∈ Z}  d(z, z')
```
Precomputed once. Center zones have lower avg_dist (surrounded by other zones);
corner zones have higher avg_dist (must cross more of the grid on average).

### 1.2 Demand: Gaussian Ride Arrival Rate

Three demand profiles used across experiments:

At each time step, zone z generates a **fixed** count of rides:

```
X[z]  =  X_max · G[z]      (rides per step, deterministic)
```

where G[z] is the Gaussian profile (different per scenario below). In the mean-field model,
λ[z] = X[z]/N is the normalized per-driver rate. Both representations are used interchangeably.

**Concrete parameters: N = 500 drivers, X_max = 3 rides/step at peak zone.**
(Calibration: λ_max = X_max/N = 3/500 = 0.006 → ~55% utilization. See Section 9.)

**Profile 1 — Single hotspot (Part 1):**
```
G[z]  =  exp( −( (r−3)² + (c−3)² ) / 8 )
X[z]  =  3 · G[z]
```
Center (3,3): X = 3.0 rides/step. Corners: X ≈ 0.3 rides/step.

**Profile 2 — Uniform (Part 2 baseline):**
```
X[z]  =  3    for all z
```
Every zone generates exactly 3 rides per step. No spatial advantage.

**Profile 3 — Two hotspots (Part 2):**
```
G[z]  =  ( exp(−((r−3)²+(c−3)²)/8)  +  exp(−((r−1)²+(c−5)²)/8) )  /  2
X[z]  =  3 · G[z]
```
Two peaks: center (3,3) and upper-right (1,5). Divided by 2 to keep total ride supply comparable to Profile 1.

**Shared: σ = 2.0**, N = 500, X_max = 3.

### 1.3 Ride Destinations

When a ride is offered at zone z, the destination z' is drawn uniformly:

```
z' ~ Uniform(Z)
```

The destination is **independent of z**. Drivers cannot predict or choose it — they only see it when the ride is offered, and then decide to accept or reject.

### 1.4 Fare

Revenue for completing a ride from z to z':

```
fare(z, z')  =  fare_rate · d(z, z'),     fare_rate = 0.5
```

Expected fare if a driver at zone z accepts any offered ride:
```
E_{z'~Uniform}[fare(z, z')]  =  fare_rate · avg_dist[z]
```

Note: center zones have **lower** expected fare per ride (shorter rides on average) but **more offers** (higher λ). This creates a tradeoff explored in the MFNE.

### 1.5 Travel Time (= Unavailability)

A driver completing a ride from z to z' is unavailable for exactly:

```
τ(z, z')  =  d(z, z')   time steps
```

They return to the idle pool at zone z' at time t + d(z, z').

---

## 2. Driver Lifecycle

### 2.1 The Key Simplification

Drivers do **not** proactively reposition. They stay at their current zone until a ride is offered. Their location only changes when they accept a ride. The only strategic choice is: **accept this ride or wait for a better one?**

### 2.2 What Happens at Each Time Step

For each idle driver at zone z at time t:

```
With prob p_offer(z, t):    a ride to z' ~ Uniform is offered
    Driver decides:
        ├── ACCEPT:  earn fare(z,z'), busy for d(z,z') steps, arrive at z' at t+d(z,z')
        └── REJECT:  stay idle at z, try again at t+1

With prob 1 − p_offer(z,t): no ride this step → stay idle at z, try again at t+1
```

### 2.3 Ride Generation and Matching

**At each time step t, zone z generates exactly X[z] rides** (fixed, deterministic, Gaussian-shaped). These are fresh every step — none carry over.

**Offer process — sequential, pool shrinks only on acceptance:**

```
pool[z, t]  =  { ride_1, ride_2, ..., ride_{X[z]} }    (fresh each step)
```

Idle drivers at zone z are served one by one in random order:
1. Next driver in queue: if pool is **empty** → gets nothing, waits.
2. If pool **non-empty** → offer one random ride from pool (destination z' ~ Uniform(Z)).
3. Driver **accepts** → ride completed, driver leaves, **ride removed from pool**.
4. Driver **rejects** → driver waits, **ride stays in pool** (available for next driver).
5. Repeat for next driver.

After all idle drivers have been processed: any rides still in pool are discarded.  
Next step: X[z] fresh rides generated regardless.

**Key point:** The pool only shrinks when a driver accepts. A rejection costs the driver their turn but does not waste the ride — the next driver can be offered the same ride.

**Mean-field offer probability:**

The pool runs out only through acceptances. Pool becomes empty after X[z] acceptances occur. If the mean acceptance rate per offered driver is p̄_accept, the pool exhausts after X[z]/p̄_accept drivers are processed.

```
p_offer(z, t)  =  min( 1,   X[z] / (N · µ_idle[z,t] · p̄_accept(z,t)) )
               =  min( 1,   λ[z] / (µ_idle[z,t] · p̄_accept(z,t)) )
```

where p̄_accept(z,t) = (1/49) · Σ_{z'} p_accept(z, z', t) is the mean acceptance rate from the policy.

Note: since p̄_accept ≤ 1, p_offer is now **larger** than in the discard-on-reject model — more drivers get an offer because rejected rides stay available.

Special cases:
- p̄_accept → 1 (everyone accepts): p_offer = min(1, λ/µ_idle) — same as before, no rejections to re-use.
- p̄_accept → 0 (everyone rejects): p_offer = 1 always — pool never depletes, every driver gets an offer.

**p̄_accept is computed from the backward induction and updated each outer MFG iteration.**

**Example — 3 rides, 6 idle drivers, p̄_accept = 0.5:**
```
pool = {r1, r2, r3},  6 drivers in random order

Driver A → offered r1, rejects  → pool = {r1, r2, r3}  (r1 stays!)
Driver B → offered r2, accepts  → pool = {r1, r3}
Driver C → offered r1, rejects  → pool = {r1, r3}
Driver D → offered r3, accepts  → pool = {r1}
Driver E → offered r1, accepts  → pool = {}
Driver F → pool empty → waits, gets nothing

Result: 3 rides completed. Pool exhausted after 3 acceptances.
p_offer = min(1, 3/(6×0.5)) = min(1, 1.0) = 1  →  all 6 drivers got an offer ✓
```

**Example — 3 rides, 2 idle drivers:**
```
Both drivers get an offer (pool has 3 rides, only 2 drivers).
p_offer = 1 regardless of p̄_accept.
After both decide, remaining rides in pool discarded.
```

---

## 3. Value Function: Finite-Horizon Bellman

### 3.1 State

Decision state: **(z, t)** = zone and time when driver is idle.  
State space: 49 × 500 = **24,500 states**.

### 3.2 Q-Values for Accept and Reject

When idle at (z, t) and offered a ride to destination z':

```
Q_accept(z, z', t)  =  fare(z, z')  +  V(z', t + d(z, z'))
                     =  fare_rate · d(z, z')  +  V(z', t + d(z, z'))

Q_reject(z, t)      =  V(z, t + 1)
```

- Q_accept: earn the fare now, then continue optimally from z' after the ride.  
  The **cost of accepting** is entirely implicit — the driver loses d(z, z') time steps
  of potential earnings by being unavailable, captured by the jump from t to t+d(z,z')
  in the V term. No separate monetary cost.
- Q_reject: sacrifice this step's income, continue optimally from z at t+1.

### 3.3 Accept/Reject Decision

Greedy decision (used for final analysis):
```
accept ride to z'  iff  Q_accept(z, z', t)  >  Q_reject(z, t)
```

i.e., accept iff:
```
fare_rate · d(z, z')  +  V(z', t + d(z, z'))  >  V(z, t + 1)
```

This is a **threshold policy** on Q_accept − Q_reject. Long rides (high fare) and rides to good zones (high future V) are accepted; short rides to dead zones are rejected.

**Smooth accept probability (sigmoid — used in outer MFG loop):**
```
p_accept(z, z', t)  =  sigmoid( (Q_accept − Q_reject) / τ )
                     =  1 / (1 + exp(−(Q_accept − Q_reject) / τ))
```
Temperature τ = 0.1. At τ → 0 this recovers the hard threshold; at τ → ∞ it's always 50/50.

### 3.4 Full Bellman Equation

Terminal condition:
```
V(z, T)  =  0     for all z
```

For t < T:
```
V(z, t)  =  p_offer(z,t) · (1/49) · Σ_{z' ∈ Z}  max( Q_accept(z, z', t), Q_reject(z, t) )
           + (1 − p_offer(z,t)) · V(z, t+1)
```

Breaking this down:
- With prob p_offer: a ride to z' is offered; driver takes the better of accept or reject.
- With prob 1−p_offer: no ride offered; driver waits, value is V(z, t+1).
- The expectation over z' is uniform, so we average max(accept, reject) over all 49 possible destinations.

For the soft (sigmoid) version used during outer loop:
```
V_soft(z, t)  =  p_offer(z,t) · (1/49) · Σ_{z'}  [ p_acc · Q_accept  +  (1−p_acc) · Q_reject ]
               + (1 − p_offer(z,t)) · V(z, t+1)
```
where p_acc = p_accept(z, z', t).

### 3.5 Boundary Conditions

If a ride would complete after the horizon (t + d(z,z') ≥ T):
```
Q_accept(z, z', t)  =  fare(z, z')    (earn the fare but get no future value)
```
If there is no time left to even start another ride (t ≥ T): V = 0.

---

## 4. Backward Induction Algorithm (Inner Solve)

Given a fixed µ_idle[z, t] for all (z, t):

```
Precompute:
  d[z, z']       for all z, z'  (49×49 matrix)
  avg_dist[z]    for all z      (49-vector)
  λ[z]           for all z      (49-vector, Gaussian)
  p_offer[z, t]  = min(1, λ[z] / µ_idle[z,t])   for all (z,t)

Initialize:
  V[z, T] = 0   for all z

For t = T−1, T−2, ..., 0:
  For each z ∈ Z:
    Q_reject = V[z, min(t+1, T)]

    expected_max = 0
    For each z' ∈ Z:                                  # average over 49 offered destinations
      t_arrive = min(t + d[z, z'], T)
      Q_acc = fare_rate · d[z,z'] + V[z', t_arrive]
      expected_max += max(Q_acc, Q_reject)             # greedy
    expected_max /= 49

    V[z, t] = p_offer[z,t] · expected_max  +  (1 − p_offer[z,t]) · Q_reject
    π[z, t] = accept_prob per z'  (sigmoid of Q_acc − Q_reject)
```

**Complexity:** O(T · |Z|²) = O(500 · 49²) ≈ 1.2M operations. Runs in milliseconds.

---

## 5. Mean Field: Forward Simulation

### 5.1 What We Track

```
µ_idle[z, t]  =  fraction of drivers idle at zone z at time t
```

(Fractions sum to ≤ 1 across zones at each t; the rest are busy delivering rides.)

### 5.2 Update Rule

Starting from µ_idle[z, 0] = 1/49 (uniform), at each time step t:

**Drivers who leave zone z** (accepted a ride):
```
leave_rate[z, z', t]  =  µ_idle[z,t] · p_offer[z,t] · p_accept(z, z', t) · (1/49)
```
This is the fraction of drivers at z who get offered a ride to z' and accept it.

**Drivers who stay idle at z** (no offer, or offered but rejected):
```
stay_rate[z, t]  =  µ_idle[z,t] · ( 1 − p_offer[z,t] · mean_accept_rate[z,t] )

where  mean_accept_rate[z,t]  =  (1/49) · Σ_{z'}  p_accept(z, z', t)
```

**Update:**
```
µ_idle[z, t+1]  +=  stay_rate[z, t]                        # drivers who waited

for each z_src, z':                                         # drivers who completed rides
  t_arrive = t_src + d[z_src, z']
  if t_arrive == t+1:
      µ_idle[z', t+1]  +=  leave_rate[z_src, z', t_src]
```

The forward simulation sweeps t = 0 → T−1 and populates µ_idle across the full time horizon.

---

## 6. MFG Fixed-Point Algorithm

The MFNE is a pair (V*, π*, µ*_idle) satisfying:
1. **Optimality:** V*, π* solve the Bellman equations under µ*_idle.
2. **Consistency:** µ*_idle is the flow induced by π* starting from µ_idle[z,0] = 1/49.

**Fictitious play:**

```
Initialize:  µ_idle[z, t] = 1/49   for all z ∈ Z, t ∈ {0,...,T}

For k = 0, 1, 2, ...:
  1. BACKWARD:  V^(k), π^(k)  ←  BackwardInduction(µ^(k)_idle)
  2. FORWARD:   µ̂^(k)_idle    ←  ForwardSimulation(π^(k))
  3. SMOOTH:    µ^(k+1)_idle  ←  α · µ̂^(k)_idle  +  (1−α) · µ^(k)_idle
  4. CONVERGE:  if  ‖µ^(k+1) − µ^(k)‖₁  <  ε,  stop
```

The L1 norm is over the full 49×500 tensor (sum of |µ_new − µ_old| across all zone-time pairs).

Smoothing: α = 0.1, ε = 10⁻⁴.

---

## 7. Part 2: Price of Anarchy

### 7.1 Social Welfare

Rides completed = rides that were both generated AND accepted by a driver. Two sources of waste:
1. **Supply waste:** more rides generated than drivers available → excess rides lost (unavoidable).
2. **Rejection waste:** driver offered a ride but rejects it → ride discarded (selfish behavior).

The social planner eliminates rejection waste by telling drivers to accept all offered rides.

Total rides completed under policy π:
```
W(π)  =  Σ_{t=0}^{T-1}  Σ_{z ∈ Z}  n_matched[z, t]
```

where n_matched[z,t] = rides actually accepted = min(n_rides, n_drivers) × mean_accept_rate[z,t].

In mean-field terms:
```
W(π)  =  N · Σ_t Σ_z  min( λ[z], µ_idle[z,t] )  ·  (1/49) · Σ_{z'}  p_accept(z, z', t)
```

**Social optimum:** planner sets p_accept = 1 for all (z, z', t), eliminating rejection waste:
```
W_opt  =  N · Σ_t Σ_z  min( λ[z], µ_idle_opt[z,t] )
```

Note: even the social optimum cannot recover supply-side waste (more rides than drivers).

**PoA = W_opt / W_MFNE** — measures how much welfare is lost purely due to selfish ride rejection.

### 7.2 Social Optimum

The social planner tells each driver which rides to accept, maximizing W_net. This is a **matching problem** at each time step:

```
max Σ_z rides_completed[z,t]
s.t.  rides_completed[z,t] ≤ µ_idle[z,t]         (can't match more than available drivers)
      rides_completed[z,t] ≤ λ[z]                  (can't match more than available rides)
      rides_completed[z,t] ≥ 0
```

At each t, this is trivially solved: rides_completed[z,t] = min(µ_idle[z,t], λ[z]).  
The non-trivial part is choosing which destination z' to send matched drivers to, which determines µ_idle[z,t'] at future times. This is where the LP lives.

**PoA:**
```
PoA  =  W_opt / W_MFNE
```

### 7.3 Finite-N Validation

Simulate N agents with explicit temporal state:
- Each agent has (current_zone, available_at_time).
- At each decision epoch, agent follows π*(z, t) — accept rides with the sigmoid probability.
- Measure: TV(µ̂_idle, µ*_idle) averaged over t, for N ∈ {20, 50, 100, 200, 500}.
- Expect TV → 0 as O(1/√N).

---

## 8. Part 3: Mechanism Design

**Zone subsidies:** Platform adds σ[z] to the fare for rides ending at zone z:

```
Q_accept_σ(z, z', t)  =  (fare_rate · d(z, z') + σ[z'])  +  V_σ(z', t + d(z, z'))
```

Positive σ[z']: incentivize drivers to accept rides to undersupplied zone z'.  
Negative σ[z']: discourage rides to already-oversupplied zone z'.

Budget: Σ_{z'} µ*_idle at z' · max(σ[z'], 0) ≤ B.

**Pigouvian correction:**

At oversupplied zone z (µ_idle[z,t] > λ[z]), an additional driver arriving makes p_offer drop for all others. The marginal external cost is:

```
τ_Pigou[z, t]  =  −∂W/∂µ_idle[z,t]  (at the selfish equilibrium)
               =  E[fare] · ∂/∂µ · min(µ, λ[z])  ·  (µ − λ[z]) / µ²
```

When µ > λ[z]: each extra driver reduces others' offer rate. This equals:

```
τ_Pigou[z, t]  =  fare_rate · avg_dist[z] · λ[z] / µ_idle[z,t]²   ·  𝟙[µ_idle > λ[z]]
```

---

## 9. Parameter Calibration

### 9.1 Average Ride Duration

For a 7×7 grid, the expected Manhattan distance between two uniformly random zones:

```
E[ |r - r'| ]  =  (1/7²) · Σ_{i,j=0}^{6} |i−j|  =  112/49  =  16/7  ≈  2.286

E[ d(z, z') ]  =  E[|r−r'|] + E[|c−c'|]  =  2 × 16/7  =  32/7  ≈  4.57  time steps
```

So the average ride blocks a driver for **4.57 time steps**.

### 9.2 Sum of Gaussian Weights (used throughout)

```
Σ_z  exp( −((r_z−3)² + (c_z−3)²) / 8 )  =  ( Σ_{i=0}^{6} exp(−(i−3)²/8) )²
```

Each row/column sum:
```
i:    0      1      2      3      4      5      6
g(i): 0.325  0.607  0.882  1.000  0.882  0.607  0.325
sum:  4.628
```

Total: 4.628² ≈ **21.42**

### 9.3 Calibrating λ_max

**Steady-state flow balance (Little's Law):**

In steady state, the rate at which drivers enter the busy pool equals the rate they exit:

```
rate_in   =  Σ_z  min( µ_idle[z], λ[z] )  ×  p_accept_avg
rate_out  =  busy_fraction / E[ride_duration]
```

Setting rate_in = rate_out:

```
Σ_z min(µ_idle[z], λ[z]) × p_accept  =  busy_fraction / 4.57
```

**Assumption:** In supply-abundant equilibrium (λ[z] < µ_idle[z] for all z — drivers are plentiful relative to rides), every generated ride gets matched:

```
Σ_z λ[z] × p_accept  =  busy_fraction / 4.57
```

With Gaussian demand: Σ_z λ[z] = λ_max × 21.42

Solving for λ_max:

```
λ_max  =  busy_fraction / ( 21.42 × 4.57 × p_accept )
        =  0.55 / ( 21.42 × 4.57 × 0.90 )
        ≈  0.006
```

Where:
- target busy_fraction = 0.55 (55% of drivers delivering rides at any moment)
- p_accept ≈ 0.90 (drivers accept ~90% of offered rides at equilibrium — selfish but not too selective)

**Result: λ_max = 0.006**

Verification of p_offer at each zone type (assuming idle_fraction = 0.45, uniform idle distribution):
```
µ_idle[z]  ≈  0.45 / 49  ≈  0.0092   (per zone)

Center (3,3):  p_offer = 0.006 / 0.0092  = 0.65   (65% of idle drivers get an offer)
Mid ring:      p_offer = 0.006×0.6/0.0092 = 0.39
Corner (0,0):  p_offer = 0.006×0.1/0.0092 = 0.065  (6.5% — very few offers)
```

This creates a strong spatial gradient: center drivers receive ~10× more offers than corner drivers.

### 9.4 Calibrating fare_rate

We want the accept/reject tradeoff to be non-trivial — drivers should sometimes want to reject a ride. 

A driver at zone z rejects a ride to z' if:
```
V(z, t+1)  >  fare_rate·d(z,z') + V(z', t+d(z,z'))
```

The rejection is worthwhile when: the ride's destination z' is poor (low future V) AND the ride is short (low fare).

For this to happen for a non-negligible fraction of rides:
- The fare for a short ride (d=1) must be smaller than the option value of waiting
- The fare for a long ride (d=10) should almost always be accepted

Average option value of waiting ≈ p_offer × E[fare] (expected value of next offer):

```
E[fare] = fare_rate × avg_dist[z] ≈ fare_rate × 4.57
option_value ≈ p_offer × fare_rate × 4.57
```

For a short ride (d=1): fare = fare_rate × 1 = fare_rate
Reject if: fare_rate < option_value ≈ p_offer × fare_rate × 4.57
i.e., 1 < p_offer × 4.57

At center (p_offer = 0.65): 1 < 0.65 × 4.57 = 2.97 → **short rides to bad zones will be rejected** ✓
At corner (p_offer = 0.065): 1 < 0.065 × 4.57 = 0.30 → **corner drivers accept everything** ✓

This is exactly the strategic behavior we want to study — center drivers are selective, corner drivers take any ride.

fare_rate = 0.5 preserves this behavior with reasonable absolute magnitudes:
- Short ride (d=1): fare = 0.5
- Average ride (d=4.57): fare = 2.29  
- Long ride (d=12): fare = 6.0

**Result: fare_rate = 0.5**

---

## 10. Open Questions (Resolve Before Coding)

- [x] **Repositioning cost:** No monetary cost — only opportunity cost of time lost while unavailable during a ride. A driver who accepts a ride to a distant zone simply loses d(z,z') time steps of potential earnings, nothing more.
- [x] **σ for Gaussian:** σ = 2. Hotspot covers roughly the center 3×3 area before decaying by 1/e.
- [x] **λ_max:** Calibrated to 0.006 (normalized, rides per driver per step at center). Derivation below.
- [x] **fare_rate:** 0.5 (revenue per unit of Manhattan distance). Derivation below.
- [x] **Rejection behavior:** Rides are ephemeral. At each step, λ[z] new rides are generated at zone z. They are offered to available drivers. If a driver rejects, the ride is discarded — it does not carry over to the next step and no other driver picks it up. Next step, λ[z] fresh rides are generated again.
- [x] **Commuter profile (Part 2):** Static two-Gaussian hotspots — one at center (3,3) and one at a corner (1,1) or (5,5), each with λ_max=0.006. λ[z] = λ_max·(G_center[z] + G_corner[z]) normalized.
- [ ] **Social optimum for Part 2:** Does the planner also control which destination z' to assign (i.e., can it pick rides from a queue), or just which drivers get matched?

---

## 10. File Plan

| File | Purpose |
|------|---------|
| `env.py` | Grid, Gaussian λ[z], distance matrix, avg_dist, fare, p_offer |
| `tabular_rl.py` | Backward induction (finite-horizon DP), sigmoid policy |
| `mfg.py` | Forward simulation (flow propagation), fictitious play loop |
| `run_part1.py` | Convergence plots, heatmaps, policy visualizations |
| `lp_opt.py` | Social optimum matching LP (Part 2) |
| `finite_n.py` | N-player simulation with temporal blocking (Part 2) |
| `baselines.py` | Random accept, always-accept, greedy baselines (Part 2) |
| `run_part2.py` | PoA table, exploitability plot, baseline comparison |
| `mechanism.py` | Subsidy mechanism, Pigouvian comparison (Part 3) |
| `run_part3.py` | PoA-vs-budget curve, subsidy heatmap |
