# Discrete homogenisation reference

`python3 verify/offaxis_reference.py` assembles and solves the reduced periodic weighted graph exactly using rational arithmetic. Translational invariance along the kernel of the phase coordinate `t=(s·x) mod n` and uniqueness of the corrector modulo constants justify the reduction. It assembles the full 3D node/edge system independently, checks its exact flux balance, and compares six exact tensors (off-axis odd/even, translation, cyclic permutation, positive and reflected patterns) and 31 even-grid closed-form controls. The reflected pattern's two xy eigenvalues are checked at each even n from 4 through 64.

This qualifies the **specified outgoing-edge lattice**, not a continuum constitutive model. Run the corresponding native test independently:

```bash
CARTAN_REQUIRE_VULKAN=1 cargo test -p cartan-homog --features gpu-fft --test spectral_smoke off_axis_and_reflected_discrete_graph_references -- --nocapture
```
