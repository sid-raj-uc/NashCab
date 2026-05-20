# Phase 2: Real-World MFG on NYC TLC Data

**Goal:** Run the MFG algorithm on one real day of NYC Uber/Lyft data (March 11, 2025).
Replace every synthetic assumption from Phase 1 with parameters extracted from the data.

---

## Model Decisions (Locked In)

### Data
- **Dataset:** HVFHV (Uber + Lyft), March 2025
- **Day:** Tuesday March 11, 2025 — plain weekday, no holidays or events
- **Time resolution:** T = 1440 time steps, one per minute
- **Timestamps:** pickup_datetime and dropoff_datetime floored to the minute

### Zones
- **All 263 TLC zones** — no zone reduction, no aggregation
- Zone ID directly from `PULocationID` / `DOLocationID` in TLC data

### Demand X[z, t]
- `X[z, t]` = number of trips that started at zone z at minute t on March 11
- Taken directly from TLC data — no smoothing, no binning
- This is observed (fulfilled) demand — a conscious modelling assumption
- Rides not taken by any driver do not appear in the data and are not modelled

### Ride Persistence
- A ride not accepted in minute t stays in the pool and is re-offered at t+1
- Rides expire after **5 minutes** — discarded at end of minute t+4 if still unclaimed
- The pool at zone z at minute t is:
  ```
  R[z, t] = X[z, t]
           + unaccepted rides from t-1  (age 1)
           + unaccepted rides from t-2  (age 2)
           + unaccepted rides from t-3  (age 3)
           + unaccepted rides from t-4  (age 4)
  ```
- `p_offer(z, t) = min(1, R[z, t] / µ_idle[z, t])`

### Fares and Duration
- `fare[z, z']` = median `driver_pay` for trips from zone z to zone z' on March 11
- `duration[z, z']` = median `trip_time` (in minutes) for trips from z to z'
- For zone pairs with no recorded trips: use citywide median as fallback

### Destination Distribution
- `P_dest[z, z']` = empirical O-D probability: fraction of trips from z that went to z'
- Replaces the uniform `1/(n-1)` assumption from Phase 1
- For zones with no outgoing trips: uniform fallback

---

## Driver Distribution (Key Design Decisions)

### Total Number of Drivers N

Estimated from the data — not guessed:

```
trips_per_minute    = total trips on March 11 / 1440
median_duration_min = median trip_time in minutes
N_on_trip           = trips_per_minute × median_duration_min
N                   = N_on_trip / 0.6
```

The 0.6 is the assumed utilization rate — drivers are on a trip ~60% of the time,
idle or between trips ~40%. This gives a realistic total driver count.

### Initial Spatial Distribution at t=0

Drivers are placed **proportional to total daily pickups per zone**:

```
drivers_at_zone_z = N × (total_pickups[z] / Σ_z total_pickups[z])
µ_idle[z, 0]      = drivers_at_zone_z / N
                  = total_pickups[z] / Σ_z total_pickups[z]
```

Zones with more rides get more drivers at the start.
This is the only thing we choose — everything after t=0 is determined by the model.

---

## Mean Field

### What the Mean Field Is

The mean field is the full time-varying trajectory of idle driver fractions:

```
µ_idle[z, t]   for z = 1..263,  t = 0..1440
```

This is a (263 × 1441) tensor. Each entry is the fraction of all N drivers
that are idle at zone z at minute t.

### What Kind of Mean Field

This is a **finite-horizon, time-varying mean field** — NOT stationary.

In a stationary MFG, you look for a single distribution µ such that:
```
µ  →  [everyone moves]  →  µ     (same µ at every step)
```

In our model, the distribution changes every minute — rush hour at 8am looks
nothing like 3am. We look for an entire **trajectory** that is self-consistent:

```
µ[z,0], µ[z,1], ..., µ[z,1440]
```

Self-consistent means: if every driver plays optimally against this trajectory,
the forward simulation of all drivers collectively produces exactly this trajectory.

### Nash Equilibrium Condition

A trajectory µ* is a Mean-Field Nash Equilibrium if:

```
BackwardInduction(µ*)  →  policy π*
ForwardSimulation(π*)  →  µ*          (same trajectory we started with)
```

The outer loop finds this fixed point iteratively.

---

## Algorithm

### Outer Loop (Fictitious Play)

```
1. Initialize µ[z, 0] proportional to daily pickups
2. Warm start: simulate one full day with always-accept policy
   → fills in µ[z, t] for all t=1..1440 (physically consistent starting trajectory)
3. Loop:
     a. Backward induction (t=1439 → 0) given current µ and R
        → produces V[z,t], π[z,z',t], mean_accept[z,t]
     b. Forward simulation (t=0 → 1439) given π
        → produces new µ[z,t] and R[z,t] (ride pool)
     c. Smooth update: µ_new = α·µ_sim + (1-α)·µ_old   (α=0.02)
     d. Convergence check: ||µ_new - µ_old||_1 < ε=1.0
```

### Backward Induction (Inner Loop)

At each minute t (going backwards):

```
R[z,t]          = ride pool at zone z (from outer loop)
p_offer(z,t)    = min(1, R[z,t] / µ_idle[z,t])
t_arr(z,z')     = min(t + duration[z,z'], T)
Q_acc(z,z',t)   = fare[z,z'] + V[z', t_arr]
Q_rej(z,t)      = V[z, t+1]
π(z,z',t)       = sigmoid((Q_acc - Q_rej) / τ)    τ=0.1
mean_accept(z,t) = Σ_{z'} P_dest[z,z'] · π(z,z',t)
E_offered(z,t)  = Σ_{z'} P_dest[z,z'] · [π·Q_acc + (1-π)·Q_rej]
V(z,t)          = p_offer · E_offered + (1-p_offer) · Q_rej
```

### Forward Simulation

At each minute t (going forward):

```
R[z,t]        = X[z,t] + carry-over rides (age 1-4 from previous minutes)
p_offer(z,t)  = min(1, R[z,t] / µ_idle[z,t])
f_acc[z,z',t] = µ_idle[z,t] · p_offer[z,t] · P_dest[z,z'] · π[z,z',t]
f_stay[z,t]   = µ_idle[z,t] - Σ_{z'} f_acc[z,z',t]

µ_idle[z, t+1]           += f_stay[z,t]
µ_idle[z', t+duration]   += f_acc[z,z',t]   (scatter)

Ride pool update:
  accepted_fraction = Σ_{z'} f_acc[z,z',t] / R[z,t]
  each age-cohort shrinks by (1 - accepted_fraction)
  age-4 rides discarded
  remaining rides age by 1, carry to t+1
```

---

## Complexity

```
n = 263 zones
T = 1440 minutes
Ride pool: 5 age cohorts

Backward induction per iteration : O(T × n²) = O(1440 × 263²) ≈ 100M ops  (~20-40s)
Forward simulation per iteration  : O(T × n²) = same
Memory (pi tensor)                : 263 × 263 × 1440 × 8 bytes ≈ 800MB
```

Runtime is acceptable — user confirmed longer runs are fine.

---

## File Structure

```
phase2/
  phase2.md              ← this file (model documentation)
  explore_tlc.ipynb      ← EDA on Jan 2025 data
  extract_march.py       ← extract March 11 data, compute X[z,t], fare, duration, O-D
  env_real.py            ← real environment (drop-in for env.py)
  tabular_rl_real.py     ← backward induction with P_dest and time-varying R
  mfg_real.py            ← forward sim with ride pool + outer fictitious play loop
  run_phase2.py          ← run MFG on March 11, produce outputs
  tlc/                   ← raw parquet files (2025, all months)
  data/                  ← processed outputs from extract_march.py
    X_zt.npy             ← demand matrix (263 × 1440)
    fare_mat.npy         ← median fare by zone pair (263 × 263)
    duration_mat.npy     ← median duration by zone pair (263 × 263)
    P_dest.npy           ← O-D probability matrix (263 × 263)
    zone_ids.npy         ← list of 263 TLC zone IDs
  outputs/
    convergence.png
    heatmap_mu.png
    value_function.png
    acceptance_rate.png
```

---

## Actual Results (March 11, 2025)

| Parameter | Value |
|-----------|-------|
| Zones | 259 (4 TLC zones had zero activity) |
| Total drivers N | 10,979 |
| Total rides | 589,841 |
| Convergence | 166 iterations, L1=0.98 |
| α used | 0.02 |
| ε used | 1.0 |
| Avg busy fraction | 61.6% |
| Citywide mean_accept | 0.763 |
| Peak idle zone | 132 (JFK Airport) |
| PoA | 1.52 |

## Immediate Next Steps

- [x] Download 2025 HVFHV data (all 12 months)
- [x] EDA notebook (explore_tlc.ipynb)
- [x] **extract_march.py** — filter March 11, compute X[z,t], fare, duration, P_dest, N
- [x] **env_real.py** — real environment class
- [x] **tabular_rl_real.py** — backward induction with time-varying R and P_dest
- [x] **mfg_real.py** — forward sim with ride pool, outer loop
- [x] **run_phase2.py** — run and produce outputs
- [ ] **writeup_phase2.tex** — LaTeX report comparing Phase 1 vs Phase 2
