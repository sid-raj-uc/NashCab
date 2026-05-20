# NashCab

**Nash Equilibrium in a Ride-Sharing Market**

MPCS 53810: Algorithmic Game Theory — University of Chicago, Spring 2026  
Siddharth Raj · Aniket Agrawal

---

## What this is

We model a ride-sharing platform (Uber/Lyft) as a **Mean-Field Game (MFG)** where each driver
decides at every minute whether to accept or reject an offered ride. We find the
**Mean-Field Nash Equilibrium** — the joint strategy from which no driver can unilaterally
deviate to earn more.

The project runs in two phases:

| | Phase 1 | Phase 2 |
|--|---------|---------|
| City | Synthetic 7×7 grid | 259 real NYC TLC zones |
| Demand | Gaussian hotspot | Real Uber/Lyft trips, March 11 2025 |
| Drivers | N=500 | N=10,979 (estimated) |
| PoA | ~1.37 | **1.52** |

**Price of Anarchy = 1.52** on real data: selfish drivers deliver only 66% of the socially
optimal number of matched rides.

---

## Structure

```
phase1/          synthetic grid MFG (env.py, tabular_rl.py, mfg.py, run_part1.py)
phase2/          real NYC MFG
  extract_march.py   filter TLC data → X_zt, fare_mat, duration_mat, P_dest, N
  env_real.py        real environment
  tabular_rl_real.py backward induction with P_dest and time-varying ride pool
  mfg_real.py        forward sim + fictitious play outer loop
  run_phase2.py      run and plot
  data/              processed tensors (not in git — run extract_march.py)
  tlc/               raw parquet files (not in git — download from TLC)
  outputs/           convergence, heatmaps, value function, acceptance rate plots
writeup_final.tex    full LaTeX report (compile with pdflatex)
```

---

## Running

```bash
# Set up environment
python3 -m venv .venv && source .venv/bin/activate
pip install numpy pandas pyarrow matplotlib

# Phase 1
python phase1/run_part1.py

# Phase 2 — extract data first (needs TLC parquet in phase2/tlc/)
python phase2/extract_march.py
python phase2/run_phase2.py

# Compile report
pdflatex writeup_final.tex
```
