#!/usr/bin/env python
"""Energy, forces, stress and Hessian of a structure with the nequix-hint checkpoint (Nequix, JAX backend).

python predict.py structure.cif
python predict.py structure.cif --hessian hessian.npy
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "models" / "nequix-hint.nqx"
MODEL_SHA256 = "61f75cdb15c2e4bdf3848b9c7471d142bc8cf6dedb33ca46a3d1c1bcc73d1b71"
EV_A3_TO_GPA = 160.21766208


def sha256_of(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_calculator(
    model_path: str | Path = MODEL_PATH, *, verify: bool = True, backend: str = "jax", **kwargs
):
    """Return an ASE calculator for the checkpoint, checked against MODEL_SHA256 unless verify=False."""
    from nequix.calculator import NequixCalculator

    model_path = Path(model_path)
    if verify and sha256_of(model_path) != MODEL_SHA256:
        raise RuntimeError(f"{model_path} is not the released nequix-hint checkpoint (SHA-256 mismatch)")
    kwargs.setdefault("use_kernel", False)
    return NequixCalculator(model_path=str(model_path), backend=backend, **kwargs)


def predict(atoms, calc=None) -> dict:
    """Energy (eV), forces (eV/Å) and Voigt-6 stress (eV/Å³, None without a cell)."""
    calc = calc if calc is not None else load_calculator()
    atoms = atoms.copy()
    atoms.calc = calc
    return {
        "energy": float(atoms.get_potential_energy()),
        "forces": np.asarray(atoms.get_forces()),
        "stress": np.asarray(atoms.get_stress()) if atoms.pbc.any() else None,
    }


def hessian(atoms, calc) -> np.ndarray:
    """Full (3N x 3N) Hessian in eV/Å²."""
    atoms = atoms.copy()
    atoms.calc = calc
    h = np.asarray(calc.get_hessian(atoms))
    n = h.shape[0]
    return h.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Energy / forces / stress / Hessian of a structure with nequix-hint.")
    parser.add_argument("structure", help="structure file in any format ASE can read (cif, xyz, extxyz, ...)")
    parser.add_argument("--model", default=str(MODEL_PATH), help="checkpoint path")
    parser.add_argument("--no-verify", action="store_true", help="skip the SHA-256 check of the checkpoint")
    parser.add_argument("--json", action="store_true", help="print all predictions as JSON")
    parser.add_argument("--hessian", metavar="FILE", help="also compute the 3N x 3N Hessian (eV/Å²) and save it as .npy")
    args = parser.parse_args(argv)

    from ase.io import read

    atoms = read(args.structure)
    calc = load_calculator(args.model, verify=not args.no_verify)
    res = predict(atoms, calc)
    if args.hessian:
        h = hessian(atoms, calc)
        np.save(args.hessian, h)
        res["hessian_file"] = args.hessian

    if args.json:
        payload = {
            "energy": res["energy"],
            "forces": res["forces"].tolist(),
            "stress": None if res["stress"] is None else res["stress"].tolist(),
            "stress_unit": "eV/Å^3 (Voigt: xx yy zz yz xz xy)",
        }
        if args.hessian:
            payload["hessian_file"] = args.hessian
        print(json.dumps(payload, indent=1))
        return

    print(f"model      : {args.model}")
    print(f"structure  : {len(atoms)} atoms, {atoms.get_chemical_formula()}")
    print(f"energy     : {res['energy']:.6f} eV  ({res['energy'] / len(atoms):.6f} eV/atom)")
    print(f"forces     : max |F| = {np.abs(res['forces']).max():.6f} eV/Å")
    if res["stress"] is not None:
        print(f"stress     : {np.round(res['stress'] * EV_A3_TO_GPA, 3).tolist()} GPa (Voigt: xx yy zz yz xz xy)")
    if args.hessian:
        print(f"hessian    : saved {h.shape} to {args.hessian}")


if __name__ == "__main__":
    main()
