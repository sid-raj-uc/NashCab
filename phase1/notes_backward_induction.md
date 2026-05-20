# Backward Induction, Q-Values, and Bellman Updates
## Explained using the MFG Ride-Sharing Model

---

## The Core Problem

A driver is at zone `z` at time `t`. They need to decide: **accept or reject this ride?**

The tricky part: this decision affects *future* earnings. Accepting a ride to a far zone means you arrive there later with fewer time steps remaining. So you can't just look at the immediate fare — you need to think ahead.

---

## Step 1: The Value Function V(z, t)

Define:

> **V(z, t)** = expected total future earnings for a driver who is idle at zone `z` at time `t`, assuming they play optimally from now on.

This is the single most important idea. If you know V, every decision becomes trivial: just pick the action that leads to the highest V.

**Terminal condition:** At `t = T = 500`, the game ends. No more earnings possible:

```
V(z, 500) = 0    for all z
```

---

## Step 2: Q-Values — Value of a Specific Action

Suppose you're at zone `z`, time `t`, and you get offered a ride to zone `z'`.

**If you accept:**
- You earn fare = `0.5 × d(z, z')` right now
- You travel for `d(z, z')` steps and arrive idle at `z'` at time `t + d(z, z')`
- From there, you'll earn `V(z', t + d(z, z'))` optimally

```
Q_acc(z, z', t) = 0.5 · d(z, z')  +  V(z', t + d(z, z'))
                  ───────────────     ────────────────────
                  immediate fare      future earnings from z'
```

**If you reject:**
- You earn nothing now
- You stay at `z`, try again at `t+1`

```
Q_rej(z, t) = V(z, t+1)
```

These are your **Q-values** — the value of each specific action in state `(z, z', t)`.

The **optimal decision** is just:
```
accept  if  Q_acc > Q_rej
reject  if  Q_acc < Q_rej
```

---

## Step 3: Backward Induction — Computing V in Reverse

Here's the key insight: **you can only compute V(z, t) if you already know V at all future times.**

So you go **backwards** from `t = T` down to `t = 0`:

```
t = 500:  V(z, 500) = 0           ← base case, trivial
t = 499:  compute V(z, 499)       using V(z', 500) which we just set
t = 498:  compute V(z, 498)       using V(z', 499) which we just computed
  ...
t = 0:    compute V(z, 0)         using V(z', 1) which we just computed
```

At each step `t`, you ask: *"If I'm at zone `z` and I play optimally, what do I expect to earn?"*

---

## Step 4: The Bellman Equation

The **Bellman equation** is the formula that computes `V(z, t)` from future V values:

```
V(z, t) = p_offer(z,t) · E_offered(z,t)  +  (1 - p_offer(z,t)) · V(z, t+1)
```

Breaking this down:

| Term | Meaning |
|------|---------|
| `p_offer(z,t)` | Probability you get a ride offer at zone z, time t |
| `E_offered(z,t)` | Expected value *given* you received an offer |
| `1 - p_offer` | Probability no offer arrives → you just wait |
| `V(z, t+1)` | Value of waiting one step |

And `E_offered` is the average over all possible destinations `z'`:

```
E_offered(z,t) = (1/(n-1)) · Σ_{z'≠z} [ π(z,z',t) · Q_acc(z,z',t)
                                        + (1-π(z,z',t)) · Q_rej(z,t) ]
```

This says: for each possible destination `z'`, you accept with probability `π` and earn `Q_acc`, or reject with probability `1-π` and earn `Q_rej`.

**In plain English:** "Value now = weighted average of what happens if offered a ride vs not."

---

## Step 5: The Sigmoid Policy — Why Not Just Hard Accept/Reject?

Technically the optimal policy is a hard threshold:

```
π*(z, z', t) = 1   if Q_acc > Q_rej
               0   if Q_acc < Q_rej
```

But this causes the **outer MFG loop to oscillate**. Here's why:

1. Hard policy flips between iterations
2. → Mean field µ swings wildly
3. → p_offer changes
4. → V changes
5. → Policy flips back
6. → Never converges

Instead, use a **smooth sigmoid**:

```
π(z, z', t) = 1 / (1 + exp(-(Q_acc - Q_rej) / τ))    with τ = 0.1
```

With `τ = 0.1`, this is still *almost* a hard threshold:
- When `Q_acc - Q_rej > 1.0`: accept with >99.9% probability
- When `Q_acc - Q_rej = 0.0`: accept with exactly 50% probability  
- When `Q_acc - Q_rej < -1.0`: accept with <0.1% probability

Near indifference the policy is smooth → no oscillation → outer loop converges.

---

## Step 6: Q-Learning vs Backward Induction — Why They're Different

### Q-Learning
Used when you **don't know** the environment dynamics. You let an agent explore, observe outcomes, and gradually estimate Q-values from experience:

```
Q(z,z',t) ← Q(z,z',t) + α · [ r + max_{a'} Q(z',t+1,a')  −  Q(z,z',t) ]
```

- Noisy (learns from sampled trajectories)
- Slow (needs many episodes)
- Necessary when dynamics are unknown

### Backward Induction (what we use)
Used when you **know everything**: the fare formula, the distance matrix, the transition structure. Compute V exactly in one backward pass.

- Exact (no noise)
- Fast (~0.5s for T=500, n=49)
- Requires known dynamics

In this model: `T=500`, `n=49`, so backward induction is `O(500 × 49²) ≈ 1.2M` operations. Q-learning would require thousands of noisy trajectories and the noise compounds across the outer MFG loop. No reason to use it.

---

## Summary — How It All Fits Together

```
Backward induction runs t = 499, 498, ..., 1, 0:

  At each t:
    1. Q_acc(z,z',t) = fare + V[z', t+d]         ← look up future V (already computed)
    2. Q_rej(z,t)    = V[z, t+1]                  ← look up future V
    3. π(z,z',t)     = sigmoid((Q_acc-Q_rej)/τ)   ← soft threshold
    4. mean_accept   = average π over all z'≠z
    5. V(z,t)        = Bellman equation            ← combines p_offer + E_offered

Output: V (49×501), π (49×49×500), mean_accept (49×500)
```

### The Full MFG Loop

```
1. Warm start: run always-accept forward sim → get physically consistent µ_idle
2. Loop:
     a. Backward induction (t=499→0) with current µ_idle → get V, π, mean_accept
     b. Forward simulation (t=0→499) with new π → get µ_new
     c. Smooth update: µ ← 0.05·µ_new + 0.95·µ
     d. If ||µ_new - µ||_1 < 0.01 → converged, stop
```

### Why This Works

The outer loop is looking for a **fixed point**: a µ_idle such that if every driver optimizes against µ_idle, they collectively produce exactly µ_idle. Backward induction finds the best response; forward simulation finds what µ that response produces; the smoothed update nudges µ toward the fixed point.

---

## Intuition for the Hotspot Results

Once you understand V, the equilibrium results make sense:

- **Center zone (3,3):** High demand → p_offer = 1.0. V(center, t) is high because rides arrive frequently. Accepting a long ride to the edge means arriving at a low-V zone. So Q_acc for long rides < Q_rej. Result: drivers **reject ~25% of rides** (mean_accept = 0.75).

- **Edge zones:** Low demand → p_offer < 1. Offers are rare. V(edge, t) is low — you might wait many steps before seeing another offer. Any ride is better than waiting. So Q_acc > Q_rej for almost all destinations. Result: drivers **accept everything** (mean_accept ≈ 1.0).

This is the **spatial selectivity gradient** — the deeper economic finding of Part 1.
