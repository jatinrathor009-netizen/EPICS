# VMD-GRU Based NILM: Research & Implementation Guide

## Executive Summary

This document analyzes the paper *"VMD-GRU Based Non-Intrusive Load Monitoring For Home Energy Management System"* (Jrhilifa, Ouadi, Jilbab, Gheouany, Mounir, El Bakali — ERERA/E2SN, Mohammed V University, Rabat, Morocco), published in *IFAC PapersOnLine 58-13 (2024), 176–181*, and explains how its **MILD (Multi-Individual Load Disaggregation)** approach can be used as a reference architecture for a VMD-based NILM project.

---

## 1. Research Paper Explanation (Chapter-by-Chapter)

### Paper Context & Reference
* **Title:** VMD-GRU Based Non-Intrusive Load Monitoring For Home Energy Management System
* **Authors:** Ismael Jrhilifa, Hamid Ouadi, Abdelilah Jilbab, Saad Gheouany, Nada Mounir, Saida El Bakali
* **Publication:** IFAC PapersOnLine 58-13 (2024) 176–181, DOI: 10.1016/j.ifacol.2024.07.479
* **Dataset used:** UK-DALE (UK Domestic Appliance-Level Electricity demand)

### Section 1: Introduction — What problem are they solving?
The paper tackles **Non-Intrusive Load Monitoring (NILM)** — estimating the power consumption of individual appliances from a single aggregate power signal, without needing a separate sensor per device. This supports **Home Energy Management Systems (HEMS)**: load shifting, demand response, and giving households itemized energy bills instead of one lump monthly number.

### Why did they do it?
* **Energy efficiency & sustainability:** Detailed, appliance-level feedback changes user behavior more effectively than aggregate monthly bills.
* **Cost:** A single smart meter running NILM software is far cheaper than smart plugs on every appliance.
* **Predictive maintenance:** Tracking an appliance's operating signature over time can flag abnormal behavior before it causes surges or failures.

### Gaps in prior work (as identified by the authors)
* CNN-based "one-to-many" models (Li et al., 2023) get less accurate as more appliances are added, and must be fully retrained to add a new appliance (MAPE 9.53%).
* Industrial-load work (Cui et al., 2022) uses VMD only for denoising, not for feature extraction, and still reports a high MAPE (8.12%).
* VMD + classical ML approaches (Ghosh et al., 2023) monitor appliance *state* (on/off) but not power *consumption*, and classical ML struggles with temporal dependencies compared to deep learning.

### What did they actually implement?
**MILD (Multi-Individual Load Disaggregation):** instead of one shared model for all appliances, a **separate disaggregation model is trained per appliance**. The aggregate power signal is first decomposed with **Variational Mode Decomposition (VMD)** into Intrinsic Mode Functions (IMFs); the IMFs most correlated with each appliance are selected as inputs (along with weather and calendar data) to a **GRU (Gated Recurrent Unit)** deep learning model for that appliance.

### What the result means & why it matters
* **VMD-based MILD:** average RMSE = **4.10 W**, average MAPE = **4.14%**
* **MILD without VMD:** average RMSE = **12.79 W**, average MAPE = **6.40%**
* **Significance:** Decomposing the aggregate signal into frequency-separated sub-signals *before* feeding a deep learning model gives it cleaner, more distinguishable input features than raw wattage alone — directly reducing both magnitude error (RMSE) and percentage error (MAPE).

---

## 2. The MILD Pipeline (Step-by-Step)

```
┌─────────────────────────────────────────────────────────────┐
│ 1. Aggregate Power Signal  Pagg(t)                           │
└──────────────────────────────┬────────────────────────────────┘
                                ▼
┌─────────────────────────────────────────────────────────────┐
│ 2. Select VMD hyper-parameters (K, α) via Salp Swarm         │
│    Algorithm (SSA) — metaheuristic optimization              │
└──────────────────────────────┬────────────────────────────────┘
                                ▼
┌─────────────────────────────────────────────────────────────┐
│ 3. VMD Decomposition → IMF1, IMF2, ..., IMF_K + Residual      │
└──────────────────────────────┬────────────────────────────────┘
                                ▼
┌─────────────────────────────────────────────────────────────┐
│ 4. Correlation analysis: select IMFs most correlated with    │
│    each target appliance (+ Calendar & Weather features:     │
│    Full Date, Temp, Dew Point, Humidity)                     │
└──────────────────────────────┬────────────────────────────────┘
                                ▼
┌─────────────────────────────────────────────────────────────┐
│ 5. Per-appliance DataFrame → Preprocessing → GRU              │
│    Disaggregation Model (one model per appliance)            │
└──────────────────────────────┬────────────────────────────────┘
                                ▼
┌─────────────────────────────────────────────────────────────┐
│ 6. Output: Estimated Power Pᵢ(t) for each appliance i         │
└─────────────────────────────────────────────────────────────┘
```

### Core equations
1. **Disaggregation model:** `Pagg(t) = Σ Pi(t) + e(t)` — aggregate power equals the sum of N appliance powers plus measurement noise.
2. **VMD decomposition:** `Pagg(t) = Σ IMFk(t) + r(t)` for k = 1..K, where each `IMFk = Ak(t)cos(φk(t))` is an amplitude- and frequency-modulated component.
3. **ADMM update rules** iteratively solve for each IMF and its center frequency `ωk` in the frequency domain until convergence.
4. **SSA fitness function:** `f(K, α) = C + RMSE(Pagg(t) − P̃agg(t))`, where `C` is the maximum correlation coefficient across modes and RMSE measures reconstruction error. Minimizing this balances **over-decomposition** (modes too similar to each other) against **under-decomposition** (information loss).

---

## 3. Variational Mode Decomposition (VMD) — Why It Matters Here

* VMD is a **non-recursive, adaptive** decomposition method (Dragomiretskiy & Zosso, 2014) that splits a signal into K band-limited IMFs using the Alternating Direction Method of Multipliers (ADMM).
* **High-frequency IMFs** capture transient/switching behavior (e.g., a microwave's inrush spike); **low-frequency IMFs** capture steady-state behavior (e.g., a fridge compressor's baseline draw).
* Feeding these separated IMFs — rather than the raw noisy aggregate wattage — into the GRU gives the model cleaner, more appliance-specific input signals, which is the core reason VMD-based MILD roughly **triples the accuracy** of the non-VMD baseline.
* The **Salp Swarm Algorithm (SSA)** automates the otherwise manual, error-prone process of picking VMD's two key hyper-parameters: `K` (number of modes) and `α` (bandwidth penalty factor).

---

## 4. Experimental Results

**Setup:** UK-DALE dataset, 10-minute time step, K = 5 modes, α = 50 (chosen via SSA/cross-correlation validation).

### Selected IMFs per appliance (Table 1)
| Appliance | IMF1 | IMF2 | IMF3 | IMF4 | IMF5 | Residual |
|---|---|---|---|---|---|---|
| Boiler | ✓ | – | – | – | – | – |
| Dishwasher | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| TV | ✓ | – | – | – | – | – |
| Fridge | – | ✓ | – | – | – | ✓ |
| Microwave | – | ✓ | ✓ | ✓ | ✓ | ✓ |
| Washing Machine | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

### MILD performance: With VMD vs. Without VMD (Table 2)
| Appliance | RMSE w/ VMD (W) | MAPE w/ VMD (%) | RMSE w/o VMD (W) | MAPE w/o VMD (%) |
|---|---|---|---|---|
| Boiler | 1.3 | 3.51 | 4.06 | 5.36 |
| Dishwasher | 2.1 | 4.21 | 6.56 | 6.43 |
| TV | 3.1 | 2.39 | 9.68 | 3.65 |
| Fridge | 6.45 | 5.26 | 20.15 | 8.03 |
| Microwave | 9.12 | 4.32 | 28.49 | 6.59 |
| Washing Machine | 2.5 | 5.12 | 7.81 | 8.33 |
| **Average** | **4.10** | **4.14** | **12.79** | **6.40** |

R² Score is ≈0.98–0.99 across all appliances in both settings, but the VMD variant consistently has far lower RMSE/MAPE — i.e., VMD improves the *precision* of the wattage estimate, not just the correlation trend.

---

## 5. Comparison with Prior/Related Work

| Study | Method | Reported Error | Key Limitation |
|---|---|---|---|
| Li et al. (2023) | One-to-many CNN | MAPE 9.53% | Accuracy drops as appliance count grows; full retrain needed per new appliance; no weather/calendar features |
| Cui et al. (2022) | IVMD + CNN-SRU (industrial loads) | MAPE 8.12% | VMD used only for denoising, not feature extraction |
| Ghosh et al. (2023) | VMD + classical ML (SVM/NN/DT/KNN) | Not power estimation | Monitors on/off state only, not consumption; classical ML weak on temporal dependencies |
| **This paper (MILD + VMD-GRU)** | Per-appliance GRU on SSA-optimized VMD IMFs + weather/calendar features | **MAPE 4.14%, RMSE 4.10 W** | Requires training one model per appliance |

---

## 6. Relation to a General NILM/HEMS Project

### Why VMD-first matters for any NILM pipeline
Raw aggregate power is an **additive mixture**: `Pagg(t) = P_fridge(t) + P_boiler(t) + P_tv(t) + ...`. Training a model directly on this mixture forces it to learn disentanglement *and* regression simultaneously. Inserting VMD first:
1. Splits `Pagg(t)` into K clean, frequency-separated IMFs.
2. Lets correlation analysis pick out which IMFs actually carry a given appliance's signature.
3. Gives the downstream deep learning model (GRU here) a structured, lower-noise input instead of one entangled aggregate curve.

### Architectural takeaways for implementation
| Design Choice | This Paper's Approach | Why It Works |
|---|---|---|
| Model structure | One GRU model **per appliance** (MILD), not one shared model | Avoids the accuracy-degradation-with-scale problem seen in one-to-many CNN approaches; new appliances can be added without retraining existing models |
| Feature selection | VMD IMFs filtered by **correlation with the target appliance**, not the whole IMF set | Reduces noise/irrelevant input, keeps each model appliance-specific |
| Hyper-parameter tuning | **SSA metaheuristic** search over (K, α) using a combined correlation + RMSE fitness function | Removes manual guesswork and prevents over-/under-decomposition |
| Auxiliary inputs | Calendar (full date) + weather (temperature, dew point, humidity) | Appliance usage correlates with time-of-day/season/weather; boosts model context beyond the power signal alone |
| Sequence model | **GRU** (lighter than LSTM, still captures temporal dependence) | Good fit for time-series appliance signatures without the full LSTM parameter overhead |

---

## 7. Practical Implementation Notes

### Software stack implied by the paper
* **Decomposition:** VMD (`vmdpy` in Python, or MATLAB's built-in `vmd()`), with ADMM solved iteratively until a convergence tolerance is met.
* **Hyper-parameter search:** Salp Swarm Algorithm (SSA) — a swarm/metaheuristic optimizer — wrapped around the fitness function `f(K, α) = C + RMSE(...)`.
* **Modeling:** GRU-based sequence model per appliance, trained on selected IMFs + calendar/weather features.
* **Dataset:** UK-DALE (5 UK homes, whole-house + appliance-level ground truth), 10-minute resampling.

### Example minimal pipeline (Python-style pseudocode)
```python
from vmdpy import VMD
import numpy as np

# 1. Decompose the aggregate signal
alpha, tau, K, DC, init, tol = 50, 0.0, 5, 0, 1, 1e-7
imfs, imfs_hat, omega = VMD(agg_power, alpha, tau, K, DC, init, tol)

# 2. Correlation-based IMF selection per appliance
def select_imfs(imfs, appliance_power, threshold=0.3):
    return [i for i, imf in enumerate(imfs)
            if abs(np.corrcoef(imf, appliance_power)[0, 1]) > threshold]

# 3. Build per-appliance feature set: selected IMFs + calendar/weather
# 4. Train one GRU model per appliance on its own feature set
# 5. Predict Pi(t) independently for each appliance
```

### Where SSA fits in
SSA searches the (K, α) space to minimize `f(K, α) = C + RMSE(Pagg − P̃agg)`, where a **higher C** signals over-decomposition (two IMFs too similar to each other relative to the original signal) and a **higher RMSE** signals under-decomposition or lossy reconstruction. The optimal (K, α) minimizes this combined score.

---

## 8. Limitations & Open Questions

* The paper trains **one model per appliance** — this scales linearly in training cost with the number of appliances, unlike (imperfect) shared one-to-many models.
* Results are reported on **UK-DALE only**; generalization to other households, countries, or appliance mixes is not directly demonstrated.
* VMD parameter selection (via SSA) is done **once, offline** — the paper does not discuss how well fixed (K, α) generalize to households with very different appliance sets or how expensive re-optimization would be for a new deployment.
* No discussion of **real-time / edge deployment cost** of VMD + SSA + GRU (VMD's ADMM solver is iterative and comparatively expensive — a relevant consideration if this pipeline needs to run on constrained hardware like a smart meter).

---

## 9. Conclusion

The Jrhilifa et al. (2024) paper demonstrates that combining **VMD-based signal decomposition**, **SSA-driven hyper-parameter optimization**, **correlation-based feature selection**, and **per-appliance GRU models (MILD)** roughly **triples disaggregation accuracy** (RMSE 4.10 W vs. 12.79 W; MAPE 4.14% vs. 6.40%) compared to the same architecture without VMD. For any NILM/HEMS project, the key transferable lessons are:

1. **Decompose before you model** — VMD unmixes the aggregate signal into frequency-separated components before any learning happens.
2. **Automate hyper-parameter selection** — a metaheuristic (SSA) removes manual tuning of K and α.
3. **Go per-appliance, not one-size-fits-all** — separate models scale better and avoid the accuracy collapse seen in shared multi-output models.
4. **Add context features** — calendar and weather data meaningfully improve appliance-level predictions beyond the power signal alone.
