# nequix-hint

**nequix-hint** is a 0.71 M-parameter E(3)-equivariant interatomic potential (Nequix,
NequIP family, JAX) with accurate vibrational properties. It was pretrained on
phonon/Hessian data and then fine-tuned on MatPES-PBE; the training protocol will be
described in the paper. It is the smallest model on the
[MatCalc-Bench](https://bench.matcalc.ai) PBE leaderboard and competes with much larger
foundation models on the vibration and thermodynamics tasks.

This repository holds the released checkpoint, a minimal inference interface (energy,
forces, stress, full Hessian) and the per-sample MatCalc-Bench predictions.

## Model

| | |
|---|---|
| Architecture | Nequix (NequIP-family E(3)-equivariant message passing, JAX), 4 layers, `128x0e + 64x1o + 32x2e + 32x3o`, `lmax = 3`, 6 Å cutoff, 89 elements (Z = 1–83, 89–94) |
| Parameters | 707,658 |
| Outputs | energy, forces, stress, full Hessian (analytic, linearised) |
| Functional | PBE |
| Checkpoint | `models/nequix-hint.nqx` — SHA-256 `61f75cdb15c2e4bdf3848b9c7471d142bc8cf6dedb33ca46a3d1c1bcc73d1b71` (weights identical to the evaluated file; only the header was reduced) |
| Header | `models/nequix-hint.config.json` (architecture and fixed `scale`/`shift`) |

## Installation

Python 3.12 is recommended (`requirements.txt` pins the versions used for the evaluation,
Linux + CUDA 12; for a CPU-only install replace `jax[cuda12]` by `jax`).

```bash
git clone https://github.com/zmyybc/nequix-hint.git
cd nequix-hint
pip install -r requirements.txt
python validate.py
```

Only the pip package `nequix==0.4.5` is needed; no OpenEquivariance kernels are
required for inference (`use_kernel=False`, the path used for all reported numbers).
Loading was additionally verified on CPU with jax 0.12.1 / equinox 0.13.8 (same energies).

## Usage

Command line (`predict.py` prints energy, forces and stress; `--hessian` additionally
saves the 3N x 3N Hessian in eV/Å²):

```bash
python predict.py structure.cif
python predict.py structure.cif --hessian H.npy
```

Python / ASE (`predict` returns a dict with `energy` in eV, `forces` in eV/Å and the
Voigt `stress` in eV/Å³; `hessian` returns the (3N, 3N) matrix in eV/Å²):

```python
from ase.io import read
from predict import load_calculator, predict, hessian

calc = load_calculator()
atoms = read("structure.cif")
atoms.calc = calc
print(atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress())

out = predict(atoms, calc)
H = hessian(atoms, calc)
```

MatCalc (the leaderboard run used `matcalc==0.8.0`; the example runs the elastic-moduli task):

```bash
pip install matcalc==0.8.0
python matcalc_example.py --n 5
```

## MatCalc-Bench (PBE) results

All 12 PBE tasks under the official `Default` protocol; MAE unless noted. Full
per-sample predictions are in `results/` (one Parquet per task, official schema),
machine-readable summary in `results/card.yaml`, comparison with the other
leaderboard models in `results/matcalc_bench_pbe.md`.

| Task | Metric | Value | Unit | n |
|---|---|---|---:|---:|
| Fingerprint distance (WBM) | d_fp | 0.277 | – | 987 |
| Formation energy (WBM, pbe64) | E_f | 43.10 | meV/atom | 987 |
| Elastic moduli (MP) | K_VRH | 18.83 | GPa | 12,122 |
| Elastic moduli (MP) | G_VRH | 19.88 | GPa | 12,122 |
| Heat capacity (Alexandria) | C_V | 0.206 | J/(mol·atom·K) | 1,170 |
| Quasi-harmonic (MatCalc) | α_V | 13.94 | ppm/K | 47 |
| Quasi-harmonic (MatCalc) | K_T | 6972.4 (22.73) | GPa | 47 |
| Thermal conductivity (PhononDB) | log₁₀κ | 0.056 | – | 103 |
| Ionic conductivity (MVL-Batt) | log₁₀σ | 0.174 | – | 740 / 748 |
| Migration barrier (NEBDFT2k) | E_m | 0.122 | eV | 1,559 / 1,681 |
| Surface energy (Crystalium) | γ_surf | 0.130 | J/m² | 1,497 |
| Grain-boundary energy (Crystalium) | γ_GB | 0.113 | J/m² | 327 |
| Adsorption energy (CMR) | E_ads | 0.223 | eV | 200 |
| Interface energy (MatCalc) | γ_int | 0.243 | J/m² | 213 |
| Work of adhesion (MatCalc) | W_adh | 0.149 | J/m² | 213 |

Notes: WBM tasks use the `wbm-random-pbe64-equilibrium-2025.2` reference with elemental
references relaxed by the model (official FP protocol). `K_T` is dominated by four
structures with discontinuous volume scans; the value in parentheses excludes them
(n = 43). The ionic-conductivity MAE is over the 740 trajectories with detectable
diffusion; the migration-barrier MAE is over converged paths only.

## Repository layout

```
models/nequix-hint.nqx            checkpoint (model weights as evaluated)
models/nequix-hint.config.json    checkpoint header
models/validation.json            three reference structures + energies for validate.py
predict.py                        load_calculator / predict / hessian + CLI
validate.py                       self-check (energies, optional Hessian finite differences)
matcalc_example.py                MatCalc-Bench usage example
results/*.parquet                 per-sample MatCalc-Bench predictions (official schema)
results/card.yaml                 task metrics, counts and model metadata
results/matcalc_bench_pbe.md      leaderboard comparison (all PBE models)
LICENSE                           MIT
```

## License

MIT — see [LICENSE](LICENSE).

## Citation

Citation will be added with the paper. Nequix: [atomicarchitects/nequix](https://github.com/atomicarchitects/nequix);
NequIP: [arXiv:2101.03164](https://arxiv.org/abs/2101.03164);
MatCalc: [arXiv:2611.40407](https://arxiv.org/abs/2611.40407).
