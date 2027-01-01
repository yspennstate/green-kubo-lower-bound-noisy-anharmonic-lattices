# Verification Scripts for *A Green--Kubo lower bound for the thermal conductivity of noisy anharmonic lattices without convexity*

- `verify_identities.py` — Symbolic checks (SymPy) of commutator and local-function identities in Sections 3--4.
- `numerics.py` — Seeded Metropolis sampling of the pinned Gibbs measure and velocity-Verlet dynamics check.
- `numerics_output.txt` — Recorded output reproduced offline (Python 3.15, NumPy, SymPy).

No step of the mathematical proofs relies on computer calculation.
- Math Brain: <https://github.com/yspennstate/math-brain-public>
- Brain Framework: <https://github.com/yspennstate/brain-framework-public>
