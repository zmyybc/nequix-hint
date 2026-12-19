| Model | Training data | Parameters | d_fp † | E_f (meV/atom) † | K_VRH (GPa) | G_VRH (GPa) | C_V (300 K) | α_V (ppm/K) | K_T (GPa) | log₁₀κ | log₁₀σ | E_m (eV) | γ_surf (J/m²) | γ_GB (J/m²) | E_ads (eV) | γ_int (J/m²) | W_adh (J/m²) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **nequix-hint (ours)** | TBMat → MatPES-PBE → PBE Hessian data | **0.71M** | **0.277** | **43.10** | **18.83** | **19.88** | **0.206** | **13.94** | **6972.4** (22.73) ⚠ | **0.056** | **0.174** | **0.122** | **0.130** | **0.113** | **0.223** | **0.243** | **0.149** |
| GRACE-3L-MatPES-PBE | MatPES-PBE | 42.11M | 0.27 | 41 | 16 | 19 | 0.47 | 15 | 24 | 0.09 | 0.21 | 0.15 | 0.13 | 0.06 | 0.19 | 0.16 | 0.14 |
| MACE-MatPES-PBE | MatPES-PBE | 9.06M | 0.32 | 54 | 18 | 17 | 0.46 | 11 | 26 | 0.12 | 0.20 | 0.15 | 0.14 | 0.09 | 0.28 | 0.21 | 0.17 |
| QET-MatPES-PBE | MatPES-PBE | 0.91M | 0.33 | 67 | 17 | 15 | 0.50 | 14 | 18 | 0.18 | 0.20 | 0.18 | 0.20 | 0.08 | 0.35 | 0.25 | 0.36 |
| TensorNet-MatPES-PBE | MatPES-PBE | 0.84M | 0.35 | 67 | 18 | 16 | 0.50 | 17 | 16 | 0.17 | 0.20 | 0.18 | 0.24 | 0.08 | 0.32 | 0.23 | 0.23 |
| GRACE-2L-OMat24-L | OMat24 | 26.39M | 0.22 | 31 | 16 | 19 | 0.18 | 13 | 19 | 0.03 | 0.19 | 0.16 | 0.11 | 0.09 | 1.10 | 4.89 | 4.71 |
| GRACE-3L-OAM-L | OMat24 → sAlex + MPtrj | 42.11M | 0.18 | 40 | 14 | 16 | 0.17 | 9 | 13 | 0.02 | 0.20 | 0.17 | 0.06 | 0.04 | 1.13 | 5.49 | 5.26 |
| MACE-OMat24 | OMat24 | 9.06M | 0.24 | 36 | 17 | 17 | 0.23 | 13 | 44 | 0.05 | 0.17 | 0.16 | 0.13 | 0.07 | 0.99 | 4.70 | 4.47 |
| UMA-S-1.2.1-OMat | OMat24, etc. | 291.48M | 0.20 | 27 | 17 | 19 | 0.17 | 13 | 19 | 0.02 | 0.19 | 0.17 | 0.09 | 0.05 | 2.04 | 13.73 | 13.44 |

**Notes:**

- **Source & units:** MatCalc-Bench leaderboard, PBE tab (https://bench.matcalc.ai/, retrieved 2026-12-19). All values are MAEs (lower is better), except `d_fp`, the mean fingerprint distance. Units: `E_f` = meV/atom; `K_VRH`, `G_VRH`, `K_T` = GPa; `C_V` = J/(mol·atom·K); `α_V` = ppm/K; `log₁₀κ`, `log₁₀σ` = dimensionless; `E_m`, `E_ads` = eV; `γ_surf`, `γ_GB`, `γ_int`, `W_adh` = J/m².
- **`log₁₀σ` (diffusion, `mvl-batt-pbe-diffusion-2025.5`):** `nequix-hint` final value **0.174** (MAE over 740/748 completed trajectories under the official 110 ps protocol; the 8 failed entries show no detectable diffusion and are excluded, consistent with the official treatment). Competitor values from the live leaderboard (retrieved 2026-12-19).
- **† WBM reference:** MatPES-trained models (including `nequix-hint`) use `wbm-random-pbe64-equilibrium-2025.2` (987 structures × 5 seeds); OMat models use MP settings (`wbm-random-pbe-equilibrium-2025.1`, 1000 × 5). `nequix-hint` `E_f = 43.10` uses FP-relaxed elemental reference energies per the official protocol (end-to-end validated; 38.73 with tabulated DFT references).
- **⚠ `K_T` outliers:** `6972.4` is the full 47-material MAE (MedAE = 19.63 GPa). Two structures exhibit discontinuous energy–volume and free-energy–volume curves during volume scaling: `fan2022__mvc-15736` (Mg(WN)₂: 326,225.2 vs 138.17 GPa) and `fan2022__mvc-8344` (MgMn₂O₅: −223.1 vs 107.19 GPa). `(22.73)` is the MAE after removing **4 extreme outliers** (|K_T error| ≥ 100 GPa, n = 43), shown for diagnostic reference only; finite predictions cannot be filtered in official submissions.
