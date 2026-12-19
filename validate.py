#!/usr/bin/env python
"""Self-check for the released checkpoint.

    python validate.py          # energies of three reference structures
    python validate.py --fd     # + analytic Hessian vs. finite differences of the forces

``models/validation.json`` stores three structures and the total energies obtained with
this exact checkpoint file on the evaluation cluster (JAX 0.5.3, CUDA, fp32). An energy
passes when ``|dE| < --tol + --rtol * |E_ref|`` (defaults 1e-4 eV and 1e-6: the node-to-node
tolerance plus a margin for CPU/GPU fp32 differences, which grow with system size).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

for _stream in (sys.stdout, sys.stderr):  # non-UTF-8 consoles (e.g. Windows GBK) and "Å"
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

from predict import MODEL_PATH, hessian, load_calculator, predict

VALIDATION = Path(__file__).resolve().parent / "models" / "validation.json"


def check_energies(calc, tol: float, rtol: float) -> bool:
    from ase import Atoms

    spec = json.loads(VALIDATION.read_text(encoding="utf-8"))["structures"]
    ok = True
    for name, s in spec.items():
        atoms = Atoms(numbers=s["numbers"], positions=s["positions"], cell=s["cell"], pbc=s["pbc"])
        e = predict(atoms, calc)["energy"]
        diff = abs(e - s["ref_energy"])
        ok &= diff < tol + rtol * abs(s["ref_energy"])
        print(f"{name:16s} n={len(atoms):3d}  E={e:.8f}  ref={s['ref_energy']:.8f}  |d|={diff:.2e}")
    return ok


def check_hessian_fd(calc, h: float = 1e-3, tol: float = 1e-2) -> bool:
    """Compare the linearised Hessian with central finite differences of the forces."""
    from ase import Atoms

    s = json.loads(VALIDATION.read_text(encoding="utf-8"))["structures"]["wbm0"]
    atoms = Atoms(numbers=s["numbers"], positions=s["positions"], cell=s["cell"], pbc=s["pbc"])
    n = len(atoms)
    h_analytic = hessian(atoms, calc)
    h_fd = np.zeros((3 * n, 3 * n))
    for j in range(n):
        for b in range(3):
            plus, minus = atoms.copy(), atoms.copy()
            plus.positions[j, b] += h
            minus.positions[j, b] -= h
            f_plus = predict(plus, calc)["forces"]
            f_minus = predict(minus, calc)["forces"]
            h_fd[:, 3 * j + b] = -(f_plus - f_minus).ravel() / (2 * h)
    rel = np.linalg.norm(h_analytic - h_fd) / np.linalg.norm(h_analytic)
    sym = np.abs(h_analytic - h_analytic.T).max()
    print(f"hessian (wbm0): rel. Frobenius error vs finite differences = {rel:.2e}; max asymmetry = {sym:.2e} eV/Å²")
    return rel < tol


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate the nequix-hint checkpoint.")
    parser.add_argument("--model", default=str(MODEL_PATH))
    parser.add_argument("--tol", type=float, default=1e-4, help="absolute energy tolerance in eV")
    parser.add_argument("--rtol", type=float, default=1e-6, help="relative energy tolerance")
    parser.add_argument("--fd", action="store_true", help="also check the Hessian against finite differences")
    parser.add_argument("--no-verify", action="store_true", help="skip the SHA-256 check of the checkpoint")
    args = parser.parse_args(argv)

    calc = load_calculator(args.model, verify=not args.no_verify)
    energies_ok = check_energies(calc, args.tol, args.rtol)
    hessian_ok = check_hessian_fd(calc) if args.fd else True
    print("VALIDATION_OK" if energies_ok and hessian_ok else "VALIDATION_FAILED")
    raise SystemExit(0 if energies_ok and hessian_ok else 1)


if __name__ == "__main__":
    main()
