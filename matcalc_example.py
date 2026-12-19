#!/usr/bin/env python
"""Evaluate nequix-hint on a MatCalc-Bench task with the settings of the leaderboard run.

    pip install matcalc==0.8.0      # version used for the submission
    python matcalc_example.py --n 5 # elastic moduli, mp-pbe-elasticity-2025.3 (first 5 entries)

The model is an ordinary ASE calculator, so every MatCalc property calculator
(``ElasticityCalc``, ``PhononCalc``, ``SurfaceCalc``, ...) takes it directly. The full
12-task run used the same calls with ``matcalc==0.8.0`` and the task-specific options
documented in the MatCalc-Bench methods; see ``results/matcalc_bench_pbe.md``.
"""

from __future__ import annotations

import argparse
import time

from predict import load_calculator

TASKS = {
    "elastic": ("mp-pbe-elasticity-2025.3.json.gz", ("mp_id", "material_id", "formula")),
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="MatCalc-Bench elastic moduli with nequix-hint.")
    parser.add_argument("--task", choices=sorted(TASKS), default="elastic")
    parser.add_argument("--n", type=int, default=5, help="number of benchmark entries")
    parser.add_argument("--model", default=None, help="checkpoint path (default: models/nequix-hint.nqx)")
    args = parser.parse_args(argv)

    from matcalc import ElasticityCalc
    from matcalc.benchmark import get_benchmark_data

    calc = load_calculator(args.model) if args.model else load_calculator()
    entries = get_benchmark_data(TASKS[args.task][0])[: args.n]
    for entry in entries:
        t0 = time.time()
        r = ElasticityCalc(calc, fmax=0.05, units_GPa=True).calc(entry["structure"])
        name = next((entry[k] for k in TASKS[args.task][1] if entry.get(k)), "?")
        print(
            f"{name:12s} K_VRH {r['bulk_modulus_vrh']:7.2f} (ref {entry['bulk_modulus_vrh']:7.2f})  "
            f"G_VRH {r['shear_modulus_vrh']:7.2f} (ref {entry['shear_modulus_vrh']:7.2f})  {time.time() - t0:5.1f}s"
        )


if __name__ == "__main__":
    main()
