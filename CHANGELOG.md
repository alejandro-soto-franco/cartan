# Changelog

All notable changes to cartan are documented here.

---

## [0.12.2] – 1 January 2027

- Fixed parallel transport on spheres near the antipode in both `transport` and
  `transport_into`. Both now form the squared length of the chord from the
  antipode directly. At a gap of one microradian, the error in the equatorial
  rotation test fell from 1.07e-4 to 2.22e-16.
- Both methods return `CutLocus` if the chord length is at most 1e-7. On
  failure, `transport_into` leaves its output buffer unchanged.
- Updated the exact dependency pins for the Rust crates that use the fix.
  See the [transport measurements](benchmarks/TRANSPORT.md).

## [0.12.1]

- Corrected the optional spectral full-field solver to iterate the conductivity
  **contrast** through the adjoint-compatible discrete periodic gradient
  projector. The old update used total flux instead of contrast polarization
  and could return unconverged tensors. Added explicit admission and
  nonconvergence errors and analytic layered reference controls.
- The spectral solver now selects the published Plancherel 1.0.1 Vulkan backend.
- Updated the facade quickstarts to Cartan 0.12 and scoped the optional GPU
  solver to single-precision scalar conductivity. No full workspace version
  bump is needed: the affected facade and homogenisation crates are 0.12.1.

---

## [0.11.1 / cartan-py 0.8.0] - 2026-12-27

### Added

- `HodgeStar::try_star_k_inv(k, abs_tol, rel_tol)` in Rust and Python,
  rejecting exact or numerically near-zero diagonal weights with explicit
  absolute and relative tolerances. Rust returns a typed `HodgeInverseError`;
  Python raises `ValueError`. The existing thresholded reciprocal and metric
  operators are unchanged. This is not a positivity certificate.
- The `cartan` facade requires `cartan-dec >= 0.11.1` so the new method
  is available through `cartan::dec` even when upgrading an old lockfile.

### Fixed

- Document that the uniform right-triangle grid is not strictly well-centred:
  square diagonals have zero circumcentric dual length in exact arithmetic.
- The Python release incorporates the workspace curvature corrections in 0.11.0
  as well as the checked Hodge inverse. See the 0.11.0 notes below for
  changes to SPD and Grassmann curvature values.

---

## [0.11.0] - 2026-11-18

The curvature fixes below change values the public API returns, so code that
calibrated against `Spd<N>` Ricci or scalar curvature, or against any
`Grassmann<N,K>` curvature, sees new numbers.

### Added

- `cartan-complex`. Abstract simplicial complexes up to dimension two, for
  neighbour graphs with no manifold structure: incidence operators `B1` and
  `B2`, triangle enumeration as sorted 3-cliques, and the Hodge decomposition of
  an edge flow into gradient, curl and harmonic parts. The gradient is a
  grounded sparse Cholesky solve and the curl a conjugate gradient projection
  that reports its true residual and whether it converged. First published on
  its own as 0.10.0; it joins the workspace release here.
- `cartan_dec::space_form_lichnerowicz_correction(kappa)` builds the
  space-form correction below as a 3x3 endomorphism on the `[Qxx, Qxy, Qyy]`
  components, with a unit test of its eigenvalues.

### Fixed

- `Spd<N>` Ricci and scalar curvature. SPD(N) with the affine-invariant
  metric is not Einstein: its scaling direction is flat. `ricci_curvature` now
  returns 1/4 tr(A) tr(B) - N/4 tr(AB) with A, B the whitened tangents, which is
  the trace of `riemann_curvature`. `scalar_curvature` is -N(N-1)(N+2)/8
  (-15/4 for SPD(3)); it previously returned -N(N+1)^2/8.
- `Grassmann<N,K>` curvature scale. With the metric tr(X^T Y) and the
  principal-angle distance, Gr(N,1) is projective space of curvature 1. The
  Riemann tensor had an extra factor 1/4, so sectional, Ricci and scalar
  curvature were four times too small. Ricci is now (N-2) tr(X^T Y) and the
  scalar curvature K(N-K)(N-2). A test pins Gr(3,1) to the unit projective
  plane.
- Lichnerowicz curvature term in the `cartan-dec` docs. The
  `apply_lichnerowicz_laplacian` documentation gave the space-form correction
  on symmetric 2-tensors as `2K * Id`. On a surface of constant sectional
  curvature K the Weitzenböck term is `2nK h - 2K tr(h) g` with n = 2, which
  is 4K on the traceless part and 0 on the trace part.

### Changed

- `weitzenbock_sphere_gap` example. It now reads the sectional curvature
  from `Sphere<3>` and uses a traceless test field. Its header states that the
  operator gap equals the callback by construction, so the example checks the
  plumbing and the unit test checks the geometry. It previously fed in 2K and
  measured the same 2K back.

---

## [cartan-py 0.7.0] - 2026-09-25

Python bindings only; the Rust crates stay at 0.10.0.

### Added

- `cartan-py` supports free-threaded CPython 3.14t. PyO3 is bumped to
  0.28 and the module declares `gil_used = false`. Every array argument
  outside `cartan-dec` now reads through a plain `Bound<PyArrayDyn<f64>>`
  copied straight into the manifold's nalgebra types, instead of rust-numpy's
  `PyReadonlyArray`, which registers each borrow in one process-wide
  `Mutex`-guarded table. Under 8 threads on free-threaded 3.14t this gives a
  sevenfold speed-up on small calls (`SPD(3).dist`, `SPD(3).log`) that
  previously ran slower than on one thread, and single-threaded calls are
  about 18 per cent faster since the table is no longer touched at all.
  `cartan-dec` keeps `PyReadonlyArray`: its arguments are mesh-sized, so one
  lock per call is negligible.

### Changed (breaking)

- `cartan-py` requires Python 3.10 or later. PyO3 0.28's lowest `abi3`
  floor is 3.10. The release builds `cp310-abi3` wheels for GIL-enabled
  interpreters and a version-specific `cp314t` wheel for the free-threaded one.

## [0.10.0]

Two new crates, a matrix-free Hodge mass for evolving metrics, and the
retirement of cartan-gpu from the workspace.

### Added

- `cartan-mimetic`: mimetic Hodge stars at every form degree. A diagonal
  star has `C(n+1, k+1)` unknowns against `C(n,k)(C(n,k)+1)/2` consistency
  equations. At `n = 2, k = 1` the system is square and gives the cotangent
  weights of DEC, negative on an obtuse triangle; at `n = 3, k = 2` it is
  overdetermined and a generic tetrahedron leaves a 17 per cent residual.
  `local_star` drops diagonality, stays consistent to machine precision, and is
  positive definite on every simplex tested, slivers, needles and caps
  included. `assemble_star` sums the local stars over a mesh with orientation
  signs, and `diagonal_star` reports whether the diagonal star exists on a cell.

- `cartan-patic`: active liquid crystals of arbitrary rotational symmetry on
  Riemannian 3-manifolds. The state is a rotor with amplitudes, a section of
  the bundle associated to the spin structure, so defect charges live in the
  binary lift of the point group. The crate contains the cyclic, dicyclic and
  polyhedral groups, invariant order parameters by Reynolds averaging, the spin
  structure as a `Z_2` cocycle, the Landau functional and its gradient flow, the
  tetrahedral complex with Whitney masses, Stokes flow with the active force at
  any harmonic degree, anchoring and no-slip, disclination detection by gauge
  holonomy, disclination cross-section profiles, the quasipotential and Conley
  decomposition, semi-Lagrangian transport, knot invariants and VTK output.

- `cartan-matfree`: a matrix-free Galerkin Hodge mass. `HostMass` keeps the
  element matrices, computed once per metric, and applies them in a
  Jacobi-preconditioned conjugate gradient solve. The iteration count stays
  independent of the mesh: 31 at both 10,836 and 17,486 interior degrees of
  freedom.

- 3D stability tests for the Maxwell evolver. The Gauss residual is at
  round-off, the energy band is the same at 500 and at 20,000 steps, and the CFL
  margin is 2.6 against 4.5 in 2D.

- `cartan-cuda`: an fp64 Hodge mass kernel, `hodge_mass_apply`, for the
  operator `cartan-matfree` builds. The cuda-oxide dependencies are pinned to
  one revision.

### Changed

- The Maxwell Ampere update is matrix-free. It densified the interior
  grade-1 mass and factorised it on every step, cubic in the interior degree of
  freedom count. It now applies the mass through `cartan-matfree` and solves by
  preconditioned conjugate gradients warm-started from `E^n`, and a step
  assembles no sparse matrix.

- `cartan-gpu` leaves the workspace. WGSL has no `f64`, and its dependency
  tree broke the 0.9.0 release. The published crate stays at 0.9.0; the
  double-precision device path is `cartan-cuda`.

- `cartan.__version__` in the Python bindings reads the crate version.

## [0.9.0]

Performance across the manifold layer and the crates built on it, and one
accuracy defect the work surfaced. No public API changes. Ratios below are
against 0.8.1, measured back to back on the same machine, and each is the
smaller of two independent runs. The workstation was busy during both, so
benchmarks whose code paths did not change drifted by up to 10%. Read the
figures below as lower bounds.

### Fixed

- `matrix_exp_skew` scaled its Pade approximant to the wrong threshold.
  `matrix_exp_general` chose the number of squarings so that `||B||_1 <= 3.4`,
  which is `theta_11` in Higham (2005) Table 2.3, the figure for an `[11/11]`
  approximant. The approximant here is `[6/6]`, whose threshold is
  `theta_6 = 0.541`. Every call left the approximant six orders short of its own
  tolerance and handed that error to the squaring stage, which doubles it at
  each step. On `SO(8)` with `||Omega||_F ~ 3.5` the round trip `log(exp(Omega))`
  came back 1e-9 wrong, against 1e-13 for the logarithm alone. At the correct
  threshold the same round trip is accurate to 1e-12, for about three further
  N x N products. `SO(N)::exp` at N = 10 is unchanged within noise.

### Changed

- `SO(N)::log` for N >= 4 reads the logarithm off one symmetric
  eigendecomposition. A rotation is normal, so its symmetric and skew parts
  `S = (R + R^T)/2 = cos(Omega)` and `A = (R - R^T)/2 = sin(Omega)` commute, and
  `Omega = V diag(theta_k / sin theta_k) V^T A` with `theta_k = arccos lambda_k(S)`.
  This is the N-dimensional form of the inverse Rodrigues formula the N = 3
  branch already uses. It replaces inverse scaling-and-squaring, which took
  repeated Denman-Beavers square roots, each up to 32 coupled iterations with
  two matrix inverses apiece, before summing a 16-term Mercator series.
  `SO(10)::log` and `SO(10)::dist` are **9.2x** faster.

  Both `sin θ_k` and `cos θ_k` are read off `R` rather than derived from one
  another: `A` acts on the invariant 2-plane of `θ_k` as the rotation generator
  scaled by `sin θ_k`, so `||A v_k||` is that sine, and `atan2` of the pair
  gives the angle. Recovering the sine as `sin(arccos λ_k)` instead loses
  roughly `1 / sin² θ`, which at `N = 10` put the round trip 4e-8 wrong on a
  random rotation, worse than the path being replaced. Measured against a
  closed form over 64 random rotations per size, `exp(log(R)) = R` improves by
  **728,000x** at `N = 4`, **495,000x** at `N = 6`, **411x** at `N = 8` and
  **20x** at `N = 10`, and geodesic constant speed by four to six orders at
  every size.

  Within roughly 1e-3 of a half-turn the picture is mixed: the logarithm is ill
  conditioned there for any algorithm, its condition number going as
  `1 / sin θ`, and this formula reads `sin θ` out of a difference of two
  entries of size one, so it sits about an order behind inverse
  scaling-and-squaring at `N >= 6`. The absolute error stays under 1.1e-9 at
  `π - θ = 1e-6`, and at `N = 4` the old path was far worse throughout that
  band, reaching 2.2e-5. Closer than 1e-7 the answer is reported as the cut
  locus rather than returned; the old path returned a value there, wrong by
  9.1e-4 at `N = 4`, without saying so.

- `Spd::check_point` decides positive definiteness by Cholesky. A Cholesky
  factorisation succeeds on exactly the positive definite matrices, so it
  settles the question without an eigendecomposition or a heap allocation. The
  spectrum is computed only when the factorisation fails, where the error needs
  `lambda_min` to report how far outside the cone the point sits. **14.7x** at
  N = 3, **19.2x** at N = 10.

- `Spd::inner` whitens through the Cholesky factor. With `P = L L^T`,
  `tr(P^-1 U P^-1 V)` is the Frobenius inner product of `L^-1 U L^-T` and
  `L^-1 V L^-T`. Four triangular solves and an O(N^2) sum replace an
  eigendecomposition and three N x N products: the literal reading formed
  `P^-1` spectrally, then built the whole product matrix to read its trace.
  **2.9x** at N = 3, **2.5x** at N = 10. Every optimiser step and every Frechet
  iteration reads the metric through `norm`, so this is the most called of the
  three.

- `Spd::geodesic` raises the spectrum to the power `t` directly. Writing
  `M^t` as `exp(t log M)` decomposed `M` twice for one answer. With the paired
  square root of `P` from one more decomposition, the call goes from four
  eigendecompositions to two: **1.8x** at N = 3 and **1.75x** at N = 10.

- `Spd::riemann_curvature` and `Spd::transport` decompose `P` once, not
  twice. Both called `sym_sqrt` and `sym_sqrt_inv` on the same matrix;
  `sym_sqrt_pair` was already there and yields both from one decomposition.
  Curvature **1.75x** at N = 3 and **1.57x** at N = 10; transport **1.41x** and
  **1.42x**. Jacobi field integration calls the curvature tensor four times and
  transports twice per step, so it is the main beneficiary.

- `integrate_jacobi` evaluates the base geodesic once per step. The
  endpoint of one step is the base point of the next, and both were computed.
  On `Sphere<10>` over 32 steps, where nothing else in this release applies,
  that alone is **1.26x**; on `Spd<6>` over 16 steps, with the curvature and
  transport work above, **1.63x**.

- `minimize_rcg` reads the slope once per iteration. The descent-direction
  test and the Armijo slope are the same inner product, computed twice.

- `nearest_corr_matrix` runs Higham's alternating projection on the stack.
  Each iteration went through `DMatrix`, allocating four times, and formed
  `diag(clamped)` to multiply by it, which is a second O(N^3) product for the
  same answer. The effect on `Corr::project_point` sits inside the noise floor
  on this machine; the change stands because it is strictly less work.

- Symmetric eigendecomposition moved to `util::eig`. It sat inside
  `util::sym`, which is `std`-only, and the orthogonal logarithm needed it.
  Without `std` the stack-based Jacobi solver now runs at every size rather
  than only at N <= 3.

### Added

- Criterion suites for `cartan-geo` and `cartan-optim`, covering geodesic
  sampling, Jacobi integration and the Frechet mean.
- `cartan-manifolds` gains cases for `Spd::inner`, `Spd::check_point`,
  `Spd::transport`, `Spd::geodesic`, `Spd::riemann_curvature` and
  `Corr::project_point`. Most of this release landed in code that had no
  benchmark.
- Tests pinning the orthogonal logarithm against a closed-form answer at
  N = 4, 6, 8 and 10 over angles from 1e-8 to within 0.1 rad of a half-turn,
  including repeated angles and fixed axes, where the eigenvectors are
  arbitrary within an eigenspace. The same construction pins `matrix_exp_skew`,
  which is what holds the Pade threshold in place.
- README examples in `cartan-geo` and `cartan-manifolds` compile and run as
  doctests, under `cfg(doctest)` so they stay out of the rendered
  documentation. The `cartan-manifolds` example called a `check` method that
  does not exist.
- `cartan-geo` gains a README covering all six of its modules. The previous one
  documented three and did not mention Chern–Simons integration or 3D
  disclination tracking at all.

---

## [0.8.1]

`cartan-gpu` joins the workspace and reaches the family version. The other
eleven published crates carry no code change in this release; they move to
0.8.1 because the workspace shares one version.

### Changed

- `cartan-gpu` is a workspace member at the family version. It had its
  own `[workspace]` and sat in the root `exclude` list, so the 0.8.0 bump
  skipped it and the registry showed 0.5.1 against 0.8.0 everywhere else. It
  now inherits the workspace version and shared package fields, and
  `cargo test --workspace` covers it.
- `cartan-gpu` takes `gpufft` from the registry. It was a path dependency on
  `../../gpufft/gpufft`, outside this repository, so the `fft`, `vulkan`,
  `cuda` and `shared` features could not be built by anyone who cloned cartan.
  Now `gpufft = "0.1.3"`.
- `Device::instance` gains an accessor. The field was held and never read.
  The external-memory interop path the crate documents needs instance-level
  access, since importing a `VkDeviceMemory` into another API goes through the
  instance rather than the device.

### Added

- `cartan-cuda`: batched double-precision manifold operations on CUDA,
  through [cuda-oxide](https://github.com/NVIDIA/cuda-rust/tree/main/cuda-oxide). Kernels are
  ordinary Rust compiled to PTX. Batched sphere `exp` and `log` agree with the
  CPU implementation to 3.22e-15, and the affine-invariant SPD(3) distance to
  9.58e-15 relative.

  This exists because of precision. WGSL has no `f64`, so anything routed
  through `cartan-gpu` is single precision while the rest of cartan is double.
  CUDA has `f64` natively, so these kernels are held to the same tolerance the
  CPU code is.

  **Not published**, and not a workspace member: cuda-oxide is not on
  crates.io and cargo rejects git dependencies at publish time; it pins a
  nightly with `rustc-dev` because it is a rustc backend, against cartan's
  stable 1.89; and it builds through `cargo oxide` rather than `cargo build`.
  It has its own workspace and sits in the root `exclude` list, so the stable
  build and CI never see it.
- A precision section in `cartan-gpu`'s README. WGSL offers `f32`, `i32`,
  `u32` and, by extension, `f16`. That suits embeddings and visualisation and
  is wrong for results the library elsewhere agrees on at 1e-14.

### Fixed

- `cartan-gpu` failed the rustdoc gate. Its `buffer` module documented
  `GpuBuffer<T>` without backticks, which rustdoc parses as an unclosed HTML
  tag. The crate was outside the workspace, so `cargo doc --workspace` never
  saw it.
- The release workflow rejected any tag. Its preflight compares the
  hardcoded release order against the workspace's publishable members, and
  `cartan-gpu` became the twelfth member without being added to the list. The
  guard was correct; the list was not.

### Removed

- `cartan-gpu-sys` is retired. It was raw FFI bindings to a vendored VkFFT;
  that job now belongs to `gpufft`. Its source no longer existed in the tree
  and its only reverse dependency was `cartan-gpu` 0.5.1. Yanked on crates.io.

### Notes

- `cartan-exterior`, `cartan-simplicial` and `cartan-feec` are yanked at 0.6.0.
  They were a port of [formoniq](https://crates.io/crates/formoniq), made
  before formoniq was published, and 0.7.0 replaced them with the upstream
  crates. Yanking does not break existing builds: a `Cargo.lock` still
  resolves them. It stops new adoption of an unmaintained fork of a live
  library.

---

## [0.8.0]

Breaking: six sparse signatures change type, `full` widens to the whole family,
and `cartan-homog`'s `serde` feature is removed. See below.

### Changed

- The facade re-exports all ten sub-crates, one capability feature each:
  `dec`, `remesh`, `stochastic`, `homog`, `full-field`, `io`, `maxwell`, plus
  the `alloc` and `std` tiers and `full`. Previously it re-exported five, so
  `remesh`, `stochastic`, `homog`, `io` and `maxwell` were unreachable through
  `use cartan::`. Default is still `std` plus `dec`. Gated re-exports carry
  `doc(cfg)` badges, so docs.rs shows the whole surface and names the flag each
  item needs.
- `full` now means the whole family, not "std plus dec". Existing users of
  that feature get a larger build, not a broken one.
- `sprs` is replaced by `nalgebra-sparse` throughout. `cartan-io` and
  `cartan-maxwell` already used it; `cartan-dec` and `cartan-homog` have joined
  them, so the workspace no longer has two sparse types. Six public
  signatures change from `sprs::CsMat` to `nalgebra_sparse::CscMatrix`:
  `exterior::ExteriorDerivative::{d0, d1}`, `line_bundle::BochnerLaplacian::matrix`,
  and `fullfield::solver::{Ilu0::factor, solve_dense_lu, Amg::build}`. CSC, not
  CSR: every assembly here builds CSC and the matvec loops walk columns to
  match. The operators are unchanged and the 84-case numerical cross-check
  passes without modification.
- `Spd::dist` no longer forms the logarithm. It inherited the default
  `||Log_P(Q)||_P`, costing four eigendecompositions: three in `log` for
  `P^{1/2}`, `P^{-1/2}` and `log(M)`, a fourth in `inner` via `sym_inv`. Only
  the spectrum of `P^{-1} Q` reaches the answer. Eigenvalues now come off
  `L^{-1} Q L^{-T}` with `P = L L^T` the Cholesky factor: symmetric, so the
  cheaper solver applies, and similar to `P^{-1} Q`, so the spectrum matches.
  SPD(3) 1830 to 405 ns, SPD(6) 5745 to 1426 ns, SPD(10) 14653 to 3884 ns.
  Distance is now cheaper than `log`. Sphere distance is deliberately untouched:
  `2*asin(||p-q||/2)` avoids the cancellation `acos(p.q)` suffers near
  coincident points.
- Four inner products no longer form a matrix product to read its trace.
  `Corr`, `QTensor3`, `SpecialOrthogonal` and `SpecialEuclidean` each built an
  N x N product and summed its diagonal. For `SO` and `SE` the quantity is
  `tr(A^T B)`, which is the Frobenius inner product exactly, so it becomes a
  dot. For `Corr` and `QTensor3` it is `tr(UV)`, which is not, so it is
  accumulated as `sum_ij U_ij V_ji` and stays correct for a non-symmetric
  argument.
- Three distances stopped falling back to `||log||`.
  `SpdBuresWasserstein::dist` now calls the closed form the crate already
  shipped as `bw_distance_sq`. `Corr::dist` uses the flat-manifold form
  directly. `Grassmann::dist` reads principal angles from the singular values
  of `Q^T P` without computing the singular vectors `log` needs, falling back
  to the tangent route for small angles where `arccos` loses precision.

  | operation | before | after | |
  |---|---|---|---|
  | `Corr::dist` N=20 | 1134 ns | 276 ns | 4.1x |
  | `SpdBuresWasserstein::dist` N=10 | 17059 ns | 6431 ns | 2.7x |
  | `Grassmann::dist` Gr(20,5) | 2796 ns | 1242 ns | 2.3x |
- SPD `exp` and `log` factor P by Cholesky. The affine-invariant formulae
  hold for any `A` with `P = A A^T`, not only the symmetric root: writing
  `A = P^{1/2} R` with `R` orthogonal, `R` passes through `log` and `exp`
  unchanged because `log(R^T X R) = R^T log(X) R` and cancels on the other
  side. So `Log_P(Q) = L log(L^{-1} Q L^{-T}) L^T` with `L` the Cholesky
  factor, which trades a full eigendecomposition for a Cholesky and two
  triangular solves and leaves one decomposition per call instead of two. A
  non-factorable `P` falls back to the symmetric root, which floors its
  eigenvalues.
- SPD `exp` and `log` share one eigendecomposition. Both called
  `sym_sqrt(p)` and `sym_sqrt_inv(p)`, which decompose the same matrix and
  differ only in the scalar map applied to its eigenvalues, so the
  decomposition was paid for twice. `sym_apply` also built `diag(f(d))` densely
  and multiplied by it, a second O(N^3) product where scaling V's columns is
  O(N^2).
- A stack-based Jacobi eigensolver for 3x3. The previous path allocated a
  `DMatrix` per call and ran a general tridiagonalise-then-QR solver. Jacobi
  needs no allocation and wins at N = 3; it loses from N = 4 upward, where the
  general solver's setup amortises, so the threshold is measured and the larger
  sizes keep the old path. N = 3 dominates SPD use: covariance matrices,
  diffusion tensors, Order2 Kelvin–Mandel.

  | SPD op | before | after | |
  |---|---|---|---|
  | `exp` N=3 | 1448 ns | 252 ns | 5.7x |
  | `exp` N=6 | 4713 ns | 1586 ns | 3.0x |
  | `exp` N=10 | 11339 ns | 4176 ns | 2.7x |
  | `log` N=3 | 1386 ns | 250 ns | 5.5x |
  | `log` N=6 | 4541 ns | 1620 ns | 2.8x |
  | `log` N=10 | 11343 ns | 4046 ns | 2.8x |

  Against Manifolds.jl, SPD(3) `exp` moves from 2.4x to 13.9x and SPD(10) from
  1.5x to 4.3x; the overall median goes from 1.9x to 2.2x. Cross-language
  agreement holds at 84 of 84 throughout, so every one of these is removed
  work rather than altered arithmetic.

  `sym_eigenvalues` also gets a Jacobi loop that skips the eigenvector
  accumulation, since the affine-invariant distance discards it.
- In-place `exp_into`, `log_into` and `transport_into`. The
  value-returning forms must materialise and return a tangent vector, which at
  ambient dimension 50 is 400 bytes moved per call. These write into a
  caller-owned buffer instead. Both traits gain them with default
  implementations that delegate, so no existing implementor breaks and only
  manifolds where it pays need override; `Sphere` does, using `copy_from` and
  `axpy` so no temporary is built either.

  | op | N = 10 | N = 50 |
  |---|---|---|
  | `exp_into` | 1.18x | 1.12x |
  | `log_into` | 1.42x | 1.61x |
  | `transport_into` | 1.05x | 1.29x |

  At N = 3 they are level with the value-returning forms, which stay the
  clearer call there. `log_into` leaves `out` untouched when it fails at the
  cut locus, so a caller reusing a buffer cannot read a stale value as a fresh
  one.

  `transport_into` uses the collapse
  `(q - cp)/(1+c) + p = (p+q)/(1+c)`, so the direction vector is never formed.
  The same collapse loses in the value-returning form, where `(p+q) * k`
  materialises a vector: 91 ns to 149 ns at N = 50.
- `Sphere::transport` no longer calls `log`. The two-log formula
  (Absil et al. 8.1.3) evaluated `log` in each direction, each paying an
  inverse trig call, a norm and a division. Written on the dot product alone it
  is `PT(v) = v - (v.w)(w/(1+c) + p)` with `c = p.q` and `w = q - cp`; both trig
  calls cancel because `cos(theta) = c` and `||w|| = sin(theta)` for unit
  vectors. S^2 37 to 7 ns, S^9 97 to 23 ns, S^49 167 to 96 ns. Against
  Manifolds.jl, 0.4x-0.9x becomes 0.9x-4.9x. The result is still re-projected:
  tangency is exact in exact arithmetic, but `w/(1+c)` amplifies rounding near
  the cut locus, where the residual reaches 4e-10 without it.
- `SelfConsistent` damps linearly at the `alloc` tier, rather than along SPD
  geodesics, because the geodesic step needs an eigen decomposition that
  requires std. Same fixed point, slower convergence. Under std it is unchanged.
- README rebuilt as an on-ramp, with the per-crate inventory left to each
  crate's own documentation. MSRV badge corrected from 1.85 to 1.89.

### Added

- `cartan::guide`: doctested chapters over the three regimes, points, fields
  and paths. `getting_started`, `manifolds`, `optimisation`, `fields`,
  `bundles`, `stochastic`, `homogenisation`, `interop`. Run by
  `cargo test --doc`, so a chapter that drifts from the API fails CI.
- Cross-language benchmarks (`benchmarks/CROSSLANG.md`) against
  Manifolds.jl, geomstats and geoopt. All four read one fixture file, so
  agreement is measured on identical inputs. 51 of 51 comparisons match to
  better than 1e-12, worst 9.4e-14, over exp, log, dist and transport on the
  sphere and SPD cone. Timing rows are gated on the values having matched.
  Against Manifolds.jl the median is 1.9x. Against the Python libraries, two to
  three orders of magnitude, which largely measures interpreter overhead.
- Criterion suite: `cargo bench -p cartan-manifolds`, over exp, log, dist
  and transport for `Sphere` and `Spd`.
- Bare-metal CI: builds the facade, `cartan-core` bare, and every alloc-tier
  crate for `thumbv7em-none-eabihf`. A feature-matrix job builds each capability
  feature alone and runs the guide doctests.
- `cartan-homog/examples/rve_to_effective.rs`: sweeps volume fraction across
  six schemes and asserts each stays inside the Reuss-Voigt bracket.

### Fixed

- The `cartan` facade never declared `#![no_std]`. The embedded
  configuration its own documentation recommended compiled on a host, where std
  stays linkable, and failed on any target without one.
- `cartan-homog`'s `alloc` tier did not build: 17 errors on
  `thumbv7em-none-eabihf`, 15 std-only float methods and 2 imports of a
  std-gated `Spd`. Transcendentals now route through `libm` behind a `#[cfg]`
  shim, matching `cartan-core`. The SPD geodesic step is gated behind std and
  falls back to the linear damping arm the function already had.
- Both shipped because no CI job had ever targeted a platform without std.
  `--no-default-features` on x86_64 proves only that the source avoids std.
- Benchmark timing methodology, twice. Per-call timing charged
  `Instant::now` overhead to every sample, reporting a 15 ns `exp` as 40 ns.
  Batching fixed that and exposed the next: with loop-invariant inputs the
  optimiser hoisted the call out of the batch, reporting 0 ns. Inputs are now
  black-boxed and the harness is cross-checked against criterion.
- `cartan-py` consumed the old `cartan-dec` signatures. It is its own
  workspace, so `cargo build --workspace` never checked it. Its declared MSRV
  was also stale at 1.85.

### Removed

- Six unused dependencies: `rayon` and `serde` from `cartan-dec` and
  `cartan-homog`, `thiserror` from `cartan-maxwell`, `rayon` and `indexmap` from
  the workspace. `rayon` was referenced nowhere in the workspace, and
  `cartan-dec` is in the default path, so every user compiled a thread pool for
  nothing.
- `cartan-homog`'s `serde` feature. It was in the default set and gated a
  dependency the crate never used. Nothing in the workspace named it.

### Known limitations

- `Grassmann::log` recovers principal angles from their cosines, which loses
  precision for small angles: on Gr(10, 3) a geodesic step of 1e-7 comes back
  as 0.84e-7 when the angles are evenly spread. `dist` inherits this through
  its small-angle fallback. The fix is the sine-based branch of Bjorck and
  Golub, taking small angles from the singular values of `(I - QQ^T)P`. That is
  a change of algorithm rather than of arithmetic and is left for its own
  release. This predates 0.8.0.
- `SpecialOrthogonal::log` at N = 10 costs 37 us on the inverse
  scaling-and-squaring path. N = 3, which is what robotics uses, is 31 ns.

### Packaging

- `cartan-io` and `cartan-maxwell` shipped with no README; both now have one.
- No crate shipped the licence text. `license = "MIT"` was set, but the file
  lived only at the workspace root, outside every package directory. Each crate
  now has a copy.
- Every published crate declares `readme`, `keywords`, `categories`,
  `documentation` and `homepage`; four previously declared a subset.

### Notes

- geoopt's `transp` is a projection onto the target tangent space, not exact
  parallel transport, which is the correct choice for an optimiser. The
  comparison verifies this each run by checking it equals geoopt's own `proju`,
  so a future change is reported rather than excused.
- `cartan-core`, `cartan-dec` and `cartan-maxwell` now inherit the workspace
  version instead of pinning their own.

---

## [0.7.0]

Breaking: the FEEC crates are gone from the published set, and the geometry
primitive changed. See below.

### Changed

- FEEC layer now comes from upstream `formoniq`. `cartan-exterior`,
  `cartan-simplicial` and `cartan-feec` are removed from the workspace and
  replaced by the `formoniq`, `simplicial`, `exterior` and `derham` crates,
  pinned at `=0.2.0`. Those three crates were a port of formoniq made before it
  was published; formoniq now ships the same stack on crates.io, so cartan no
  longer has a copy of it.
- Geometry is stored as squared edge lengths (`MeshLengthsSq`), matching
  upstream. This is the Regge primitive: the per-cell metric is linear in it, so
  a prescribed metric evolution enters polynomially rather than through square
  roots, and indefinite signatures stay representable. `FlrwDriver` consequently
  scales its stored data by `a(t)^2` where it previously scaled lengths by
  `a(t)`; the length-level behaviour is unchanged and is covered by a test.
- `cartan-io` drops its `sprs` and exterior-algebra dependencies, which it
  did not use. Field reconstruction now goes through `WhitneyInterpolant` and
  `Sampler`, which returns ambient-frame values, the frame VTK consumers expect.
- `cartan-io`'s MDD writer is rewritten from the format specification and
  now rejects ragged frames and time/frame count mismatches, neither of which
  the MDD container can represent.
- `cartan-dec`, `cartan-homog` and the rest of the stack are untouched, and
  `sprs` remains the workspace sparse-matrix default.

### Added: v1.3 (full-field enhancements)

- DifferentialCompliance scheme (`cartan-homog::schemes`): Norris–Davies
  dual variant of the differential scheme, integrating `dS*/df` on compliance.
  Physically preferred for soft inclusions (dry-pore, crack limit). The primal
  `Differential` and dual `DifferentialCompliance` are both exposed; the 0.008%
  gap vs ECHOES's DIFF is a primal-vs-dual formulation choice (Milton 2002
  Ch. 10.12), not a bug.
- Lebedev quadrature for anisotropic-reference Hill tensor (`cartan-homog::shapes::lebedev`):
  degree-14 grid on S² (exact up to degree-3 spherical harmonics). `Sphere::hill`
  now falls through to Lebedev for an anisotropic reference; previously
  returned an error.
- μCT voxel import for FullField (`cartan-homog::fullfield::voxelize`):
  `load_voxel_raw_u8(path, N)` reads N³ u8 phase-id binary files (Digital
  Porous Media Portal / Imperial College Berea / NIST CBT convention);
  `FullField::homogenize_voxel(voxel, props)` runs the cell problem directly
  on voxel-tagged tets.
- Two-level aggregation AMG preconditioner (`cartan-homog::fullfield::solver`):
  strong-connection graph → greedy aggregation → piecewise-constant prolongation
  → Galerkin coarse operator → cached LU factor. V-cycle with damped Jacobi
  pre/post-smoother. `solve_with_fallback` now escalates
  `Jacobi-PCG → ILU(0)-PCG → AMG-PCG → dense LU`.
- Conforming red (1-to-8) tet refinement (`cartan-remesh::primitives_3d`):
  `red_refine_tets_uniform` bisects all 6 edges per tet, produces 8 sub-tets
  via the Bey decomposition. Edge midpoints are shared across adjacent tets
  (HashMap cache), so the refined mesh is conforming. Complements the v1.2
  non-conforming barycentric refinement.

### Added: v1.2 (full-field v1.2)

- 3D tet-mesh barycentric refinement in `cartan-remesh::primitives_3d` (non-conforming).
- Periodic BCs for the full-field cell problem (slave→master DOF elimination, gauge-vertex anchor).
- Dense LU fallback (`solve_dense_lu`) + ILU(0) preconditioner for the solver ladder.
- Macroscale slab Darcy solver (`cartan-homog::fullfield::macroscale`).
- Hausdorff gate for adaptive-refinement vs analytic transition-layer sets.

### Added: v1.1 (full-field v1)

- Full-field DEC cell-problem solver for Order2 RVEs (`cartan-homog::fullfield`).
- Kuhn-triangulated periodic cube mesh builder.
- P1-FEM stiffness + RHS assembly; volume-averaged effective tensor.
- Reliability indicator `d_AI(C_MF, C_FF)` via affine-invariant SPD distance.

### Added: v1 (homogenisation foundation)

- cartan-homog (new crate): mean-field and full-field homogenisation of
  random media on SPD manifolds, generic over tensor order (Order2 = 3×3
  conductivity, Order4 = 6×6 Kelvin–Mandel stiffness).
  - `TensorOrder` trait with `spd_geodesic_step` delegating to `cartan-manifolds::Spd<N>`.
  - Shape catalogue: `Sphere`, `Spheroid`, `PennyCrack`, `Ellipsoid` (Carlson RD),
    `SphereNLayers` (Herve–Zaoui). `UserInclusion = Arc<dyn Shape<O>>`.
  - 10 schemes matching ECHOES's feature set: `VoigtBound`, `ReussBound`,
    `Dilute`, `DiluteStress`, `MoriTanaka`, `SelfConsistent` (SPD-geodesic
    fixed-point), `AsymmetricSc`, `Maxwell`, `PonteCastanedaWillis`, `Differential`.
  - `--features stochastic`: `WishartRveEnsemble` with Karcher-mean aggregation
    via affine-invariant SPD metric.
  - `--features full-field` (β scaffold): `FullField<O>`, `PeriodicCubeMeshBuilder`,
    `voxelize`/`mesh`/`cell_problem`/`solver` module tree, `reliability_indicator_order2`.
    Full DEC cell-problem assembly is v1.1.

- cartan-homog-valid (new crate, unpublished): ECHOES-backed numerical
  validation harness.
  - Fixture loader with `CARTAN_HOMOG_FIXTURES_DIR` env var for external sets
    (default = in-repo `fixtures/basic/`).
  - `assert_spd_close_o2!` / `assert_spd_close_o4!` macros using affine-invariant
    SPD distance with 4-tier tolerance ladder (exact/tight/iterative/qsens).
  - Python generator (`cartan-homog-valid/python/generate_fixtures.py`) drives
    ECHOES via its wheel (Zenodo DOI 10.5281/zenodo.14959866) and emits NPZ + JSON
    meta pairs per test case.
  - 8-case committed basic fixture set (3 fractions × 7 schemes × 2 orders for
    iso-matrix spheres subset), 42-case extended set held out of the tree under
    `$CARTAN_HOMOG_FIXTURES_DIR/v1/`.
  - Integration test: all 8 basic cases agree with ECHOES to `d_AI < 2.5e-15`.
  - Capstone fractured-sandstone pipeline test: 7 depths, Mori–Tanaka with
    depth-varying penny-crack density, crack-induced anisotropy verified,
    JSON report emitted.

### Changed

- Workspace members include `cartan-homog` and `cartan-homog-valid`.
- `cartan/Cargo.toml` version pins bumped 0.4 → 0.5 to match workspace.

---

## [0.5.0] - 2026-04-14

### Added

- cartan-stochastic (new crate): stochastic analysis on Riemannian manifolds.
  Foundation for the downstream `hsu` / `bismut` / `elworthy` stack and any
  Bismut–Elworthy–Li Greeks work built on cartan.
  - `OrthonormalFrame<M>` and `random_frame_at`: orthonormal frames over any
    `Manifold` with modified Gram–Schmidt re-orthonormalisation against the
    Riemannian metric.
  - `horizontal_velocity`: `R^n → T_pM` lift via a frame.
  - `stratonovich_step` and `stochastic_development`: the Eells–Elworthy–Malliavin
    construction of Brownian motion on a manifold via the orthonormal frame bundle.
    Available for any manifold implementing `Manifold + Retraction + VectorTransport`
    through the blanket `StratonovichDevelopment` marker trait.
  - `wishart_step`: Itô-Euler step of the Wishart SPD diffusion.
  - Validated against the S² heat kernel: `E[z_T] ≈ e^{-T}` recovered to Monte
    Carlo precision at 400 paths.

- cartan-manifolds: `SpdBuresWasserstein<N>`: the SPD cone with the
  Bures–Wasserstein (optimal-transport) metric, an alternative to the existing
  affine-invariant `Spd<N>`. Coincides with the L²-Wasserstein metric on centred
  Gaussian measures.
  - Manifold impl with closed-form `inner`, `exp`, `log` via a Lyapunov solver
    in the P-eigenbasis.
  - Retraction delegates to `exp` (Cartan-Hadamard-like global completeness).
  - `VectorTransport` via the Fréchet derivative of the retraction, enough
    structure to plug into `stochastic_development`. Exact `ParallelTransport`
    and `Curvature` impls are deferred until an elworthy/bismut consumer reads them.
  - Standalone `bw_distance_sq()` helper for the closed-form 2-Wasserstein
    squared distance between centred Gaussians.

- cartan-geo: `integrate_jacobi_along_path`: RK4 Jacobi-field integration
  along arbitrary `C²` base curves, not just geodesics. Velocity is reconstructed
  per step via `log`. Enables Jacobi-along-SDE-path computation directly on
  trajectories produced by `stochastic_development`.

- cartan-py: Python bindings for the L1 stochastic primitives.
  - `cartan.stochastic_bm_on_sphere(intrinsic_dim, p0, n_steps, dt, seed)` for
    sphere dimensions 1..=9.
  - `cartan.stochastic_bm_on_spd(n, p0, n_steps, dt, seed)` for SPD dimensions
    2..=5 (affine-invariant metric).
  - `cartan.wishart_step(x, shape_param, dt, seed)` for SPD dimensions 2..=5.

- benchmarks: `cartan-bench` gains stochastic-primitive benchmarks
  (`horizontal_velocity`, `stratonovich_step`, `stochastic_development_32`,
  `wishart_step`) across sphere dims 2..50 and SPD dims 2..5. JSON-line
  output rendered on `cartan.sotofranco.dev/performance/stochastic`.

- docs: `cartan-docs` gains a full `/stochastic/*` section plus
  `/manifolds/spd-bures-wasserstein` and `/performance/stochastic` pages.

### Fixed

- no_std build: `cartan-core::bundle` and the `VecSection` impl now gate
  behind `feature = "alloc"`, which they always required but previously
  failed to declare. The bare-`no_std` CI job compiles cleanly.
- clippy: cleaned up pre-existing `needless_range_loop` warnings in
  `cartan-core::fiber` and `cartan-dec::levi_civita` so the
  `cargo clippy --workspace -- -D warnings` CI gate passes.

### Changed

- All 7 workspace crates bumped to 0.5.0.
- `cartan-py` bumped to 0.5.0 on PyPI; `__version__` now reports the crate
  version correctly (previously hard-coded to the initial 0.1.7 placeholder).

---

## [0.4.0] - 2026-04-11

### Added

- cartan-core: fibre bundle traits for covariant field transport on simplicial meshes.
  - `Fiber` trait: abstract fibre type with SO(d) representation map `transport_by`.
  - `FiberOps` trait: component-wise arithmetic for generic covariant Laplacian.
  - `Section` / `VecSection`: fibre element per mesh vertex.
  - `DiscreteConnection<D>` trait: SO(D) frame transport per edge.
  - `EdgeTransport2D` / `EdgeTransport3D`: SO(2)/SO(3) storage.
  - `CovLaplacian`: generic covariant Laplacian over any `FiberOps + DiscreteConnection`. Positive-semidefinite (DEC convention).
  - `U1Spin2` fibre: nematic on 2-manifolds (spin-2 phase rotation).
  - `TangentFiber<D>` fibre: R^D vector with fundamental SO(D) representation.
  - `NematicFiber3D` fibre: traceless symmetric 3x3, 5 components (Q -> R Q R^T).
- cartan-dec: `levi_civita_2d()` builds `EdgeTransport2D` from triangle mesh geometry via `ConnectionAngles`. Verified against `BochnerLaplacian<2>` on icosphere.
- cartan-dec: `cartesian_3d_connection()` builds `EdgeTransport3D` + `CovLaplacian` for periodic Cartesian grids with SO(3) identity transport.

---

## [0.3.0] - 2026-04-10

### Added

- cartan-dec: `line_bundle` module with `Section<K>` (complex section of L_k), `ConnectionAngles` (discrete Levi-Civita on primal and dual edges), `BochnerLaplacian<K>` (sparse Hermitian Laplacian on L_k), and `defect_charges` (exact discrete Poincare–Hopf topological charge).
- cartan-dec: extrinsic operators module: `KillingOperator`, `ExtrinsicDiv`, `ExtrinsicGrad`, and viscosity Laplacian for surface Stokes problems.
- cartan-dec: augmented Lagrangian Stokes solver on triangle meshes with Killing vector projection.
- cartan-dec: circumcentric Hodge star for `well_centered` meshes.
- cartan-dec: torus mesh generator with a `well_centered` option.

---

## [0.2.0] - 2026-04-08

### Added

- cartan-remesh (new crate): adaptive remeshing primitives for triangle meshes on Riemannian manifolds. Five primitive operations (`split_edge`, `collapse_edge`, `flip_edge`, `shift_vertex`), all generic over `M: Manifold`. `collapse_edge` includes a foldover guard via signed-area orientation check. Length-cross-ratio (LCR) conformal regularisation with reference snapshot, spring energy, and gradient placeholder. `adaptive_remesh` driver with curvature-CFL split criterion and foldover-guarded collapse pass. `needs_remesh` predicate. `RemeshLog` records all mutations for downstream field interpolation. `RemeshConfig` with curvature scale, edge length bounds, area bounds, and smoothing parameters.
- cartan-dec: sparse `ExteriorDerivative` via `sprs::CsMat<f64>` (replaces dense `nalgebra::DMatrix`). K-generic const-generic operators: `ExteriorDerivative`, `HodgeStar`, and `Operators` are now parameterised over `<M: Manifold, const K: usize, const B: usize>`. New `from_mesh_generic` constructors on `HodgeStar` and `Operators` for any manifold (not just flat `Euclidean<2>`).
- cartan-dec: K-generic geometric primitives on `Mesh<M, K, B>`: `simplex_volume`, `boundary_volume`, `simplex_circumcenter`, `boundary_circumcenter` via Gram determinant and tangent-space equidistance system. `from_simplices_generic` constructor for arbitrary K. Dense linear algebra helpers (`dense_determinant`, `dense_solve`, `permutation_sign`).
- cartan-dec: K-generic `apply_scalar_advection_generic` and `apply_divergence_generic` using tangent-vector velocity fields and adjacency-map traversal (O(V * avg_degree)).
- cartan-dec: `rebuild_topology` on `Mesh<M, K, B>` for full boundary/sign/adjacency reconstruction after topology-changing mutations (split, collapse, flip).
- cartan-dec: K=4 tetrahedral mesh support via `from_simplices_generic` (adjacency, volume, `simplex_circumcenter` verified; exactness requires full chain complex).

### Changed

- cartan-dec: `HodgeStar` storage changed from three separate `pub star0/star1/star2: DVector<f64>` fields to `pub star: Vec<DVector<f64>>` indexed by degree. Backward-compatible accessors `star0()`, `star1()`, `star2()` and `star_k(k)` / `star_k_inv(k)` provided.
- cartan-dec: `Operators` struct now has const generics `<M, K, B>` (default `<Euclidean<2>, 3, 2>` for backward compatibility). `mass` field is `Vec<DVector<f64>>` (replaces `mass0`/`mass1`; backward aliases retained).
- cartan-dec: `apply_scalar_advection` and `apply_divergence` are now thin wrappers around their generic counterparts. The old DVector-layout APIs are preserved.
- cartan-dec: `ExteriorDerivative::from_mesh_sparse_generic` is now `pub` (was private).

### Fixed

- cartan-dec: CSC sparse matrix-vector product in `apply_laplace_beltrami` was iterating `outer_iterator()` as rows instead of columns (CSC format). Fixed to correct column-major traversal.
- cartan-dec: CSR transpose-view matvec in divergence was swapping row/column indices. Fixed to standard CSR row iteration.

---

## [0.1.7] - 2026-03-29

### Added

- Python bindings (`pip install cartan`): full PyO3 bindings exposing every manifold, optimiser, geodesic tool, and DEC operator to Python 3.9+ with zero-copy numpy interop. A single abi3 wheel covers all supported Python versions.
  - Manifolds: `Euclidean(n)`, `Sphere(n)`, `SO(n)`, `SE(n)`, `SPD(n)`, `Grassmann(n,k)`, `Corr(n)`, `QTensor3`, `FrameField3D`
  - Optimisation: `RGD`, `RCG`, `RTR`, `FrechetMean`
  - Geodesics: `Geodesic`, `CurvatureQuery`, Jacobi field integration
  - DEC: `Mesh`, `Operators`, advection, divergence
  - Holonomy: disclination scanning, winding number computation
  - Batch operations: `dist_matrix`, `exp_batch`
  - Hypothesis property-based tests for all manifold bindings
- CI: Python bindings test workflow (pytest across Python 3.9-3.13, wheel smoke test)
- CI: PyPI publish workflow via OIDC trusted publishing on `cartan-py-v*` tags
- Published to PyPI as `cartan` (not `cartan-py`): https://pypi.org/project/cartan/

### Fixed

- `Sphere::dist`: replaced `arccos(p . q)` with the numerically stable half-chord formula `2 * asin(||p - q|| / 2)`. The old formula suffered catastrophic cancellation near p == q, returning ~1.5e-8 instead of 0.
- `Sphere::dist` at antipodes: previous test tolerance was too tight for the haversine path; corrected.
- `Grassmann`: subspace equality test used raw matrix comparison instead of principal-angle check.
- `S^1` curvature test: expected value corrected.

---

## [0.1.6] - 2026-03-25

### Added

- cartan-py crate: PyO3 scaffold, maturin build system, numpy conversion helpers, dimension dispatch macros, Python exception hierarchy mapping `CartanError`/`DecError`.

### Changed

- `cartan-py` excluded from the Rust workspace (PyO3 cdylib with `extension-module` cannot link as a standalone test binary). Uses its own standalone `[workspace]` table.

### Note

v0.1.6 was partially uploaded to PyPI and superseded by v0.1.7. Use v0.1.7.

---

## [0.1.5] - 2026-03-25

### Added

- `cartan` facade: `full` feature (default) makes `cartan-dec` optional. Disabling it (`default-features = false, features = ["alloc"]`) gives a no_std-compatible facade that excludes the mesh/PDE layer. `full` implies `std`; `std` implies `alloc`.
- `cartan` facade: `std` and `alloc` feature flags that propagate to all sub-crates, so embedded users no longer need to list sub-crates individually.

### Fixed

- README: removed em dashes (style consistency).
- `cartan` facade: `full = ["dep:cartan-dec"]` now also implies `std`, fixing unused-import warnings in `cartan-geo/src/jacobi.rs` that appeared when the facade was built without explicit std propagation.

---

## [0.1.4] - 2026-03-25

### Added

- no_std + alloc support for `cartan-manifolds`, `cartan-geo`, and `cartan-optim`. All four sub-crates (cartan-core, cartan-manifolds, cartan-geo, cartan-optim) now compile with `default-features = false, features = ["alloc"]` on any target with a global allocator. Float arithmetic uses `libm` when `std` is absent.
- Available without `std`: `Euclidean<N>`, `Sphere<N>`, `SpecialOrthogonal<N>`, `SpecialEuclidean<N>`, `Grassmann<N,K>`, all cartan-optim algorithms, `Geodesic`, `CurvatureQuery`, `integrate_jacobi`.
- `nalgebra/libm` feature enabled unconditionally in cartan-manifolds and cartan-geo so that `f64: RealField` is satisfied in no_std mode without a separate simba dependency.
- `ComplexField` and `RealField` trait imports in source files gated behind `#[cfg(not(feature = "std"))]` so they do not produce unused-import warnings in std builds.
- CI: `no-std-check` job added, building cartan-core (bare no_std), cartan-manifolds, and cartan-geo under `--no-default-features --features alloc` on each PR, pinned to Rust 1.85.
- README: dedicated **Embedded and no_std Targets** section with feature tier tables, correct `Cargo.toml` snippets for embedded users, and an SO(3) attitude control example.

### Changed

- `cartan-manifolds`: `qtensor`, `frame_field`, `corr`, `spd` modules reclassified from `alloc`-gated to `std`-gated. These modules require `symmetric_eigen()` (Jacobi iteration) which depends on std float behaviour. `grassmann` remains `alloc`-gated since it uses `DMatrix`/SVD but not eigendecomposition.
- `cartan-manifolds/util`: `sym` module reclassified from `alloc`-gated to `std`-gated for the same reason.
- `cartan-geo`: `disclination` and `holonomy` modules reclassified from `alloc`-gated to `std`-gated. Both depend on `std::collections` (HashMap, HashSet, VecDeque) and `frame_field::d2_gauge_fix` which is itself std-gated.
- `cartan-manifolds/Cargo.toml`, `cartan-geo/Cargo.toml`: `nalgebra/std` and `nalgebra/alloc` are now threaded through the respective crate-level feature flags rather than being hardcoded on the dependency line.
- CI: `test` job toolchain pinned to `dtolnay/rust-toolchain@1.85` for consistency with the new `no-std-check` job.

### Not changed

- `cartan-dec` has no no_std support and is not expected to gain it. It depends on rayon, thiserror, and serde and operates on heap-allocated mesh structures. Embedded users should not depend on `cartan-dec`.
- The `cartan` facade crate unconditionally re-exports `cartan-dec` and therefore requires std. **Embedded and no_std users must depend on the sub-crates directly** (see README).

---

## [0.1.2] - 2026-03-17

### Added

- `cartan-geo`: no_std/alloc feature flags. `Geodesic::sample` and `JacobiResult`/`integrate_jacobi_field` are now gated behind `#[cfg(feature = "alloc")]`. `Geodesic::sample_fixed<const N>` added for the no_alloc tier.
- `[package.metadata.docs.rs] all-features = true` added to all six crates so docs.rs builds feature-gated items.

### Changed

- `cartan-manifolds`: Weingarten correction in `Connection` impl for `Sphere<N>`, `SpecialOrthogonal<N>`, `Grassmann<N,K>`, and `SpecialEuclidean<N>`. `riemannian_hessian_vector_product` now returns the correct Riemannian Hessian-vector product (not the ambient Euclidean one). `Spd<N>` uses the full affine-invariant Christoffel formula -- no Weingarten correction needed.
- `cartan-dec`: Bochner and Lichnerowicz Laplacian curvature corrections upgraded from scalar `Option<f64>` to vertex-indexed tensor callbacks (`Option<&dyn Fn(usize) -> [[f64; 2]; 2]>` and `Option<&dyn Fn(usize) -> [[f64; 3]; 3]>`). See `Operators::apply_bochner_laplacian` and `apply_lichnerowicz_laplacian`.
- `cartan-dec`: `Mesh` is now generic over any `M: Manifold` as `Mesh<M, const K: usize = 3, const B: usize = 2>`. `FlatMesh = Mesh<Euclidean<2>, 3, 2>` is a permanent public alias. All internal consumers updated to the two-argument `Operators::from_mesh(&mesh, &Euclidean::<2>)` API.
- `cartan-manifolds`, `cartan-optim`: no_std/alloc feature flags (landed in 0.1.1, documented here for completeness).
- Doctests across `cartan-manifolds` changed from `ignore` to `no_run` or runnable where possible. Zero bare `ignore` annotations remain.

### Fixed

- `cartan-manifolds`: Clippy `needless_return` in `Sphere::check_point`, `Sphere::check_tangent`, `Grassmann::check_point`, `Grassmann::check_tangent` (#[cfg] blocks).
- `cartan-manifolds`: Clippy `op_ref` in `SpecialEuclidean::riemannian_hessian_vector_product` (unnecessary `&` on matrix operands).
- `cartan-manifolds`: Clippy `doc_overindented_list_items` in `SpecialEuclidean::riemannian_hessian_vector_product` doc comment.
- `cartan-dec`, `cartan-manifolds`: rustdoc `broken_intra_doc_links` in `hodge.rs`, `mesh.rs`, `grassmann.rs`, `sphere.rs`, `se.rs` (bracket sequences in maths formulae misinterpreted as item links; escaped with `\[`, `\]` or wrapped in backticks).
- `cartan-optim`: Remaining `ignore` doctest in `lib.rs` changed to `no_run`.
- Code formatting (`cargo fmt`) applied across the full workspace.

---

## [0.1.1] - 2026-03-10

### Added

- `SymmetricPositiveDefinite<N>` (`Spd<N>`): all 7 traits. Affine-invariant metric, K <= 0 (Cartan–Hadamard), full Riemannian HVP via Christoffel symbols.
- `Grassmann<N,K>`: all 7 traits. Gr(N,K) with principal angles, horizontal representation, Boumal 2022 Weingarten correction.
- `Corr<N>`: all 7 traits. Correlation matrices with flat Frobenius metric, Higham alternating-projections for `project_point`.
- `cartan-dec`: discrete exterior calculus layer -- `Mesh<M,K,B>`, `FlatMesh`, `ExteriorDerivative` (d0, d1), `HodgeStar` (star0, star1, star2), `Operators` (Laplace–Beltrami, Bochner, Lichnerowicz), advection, divergence.
- `cartan-optim`: Riemannian trust region (RTR/Steihaug-Toint) added.
- `cartan-manifolds`, `cartan-optim`: initial no_std/alloc feature flags.

### Changed

- `SpecialEuclidean<N>`: `Connection` impl updated with SO block Weingarten correction and flat translation block.
- `SpecialOrthogonal<N>`: Cayley map registered as formal `Retraction` trait impl (was previously only available as `cayley_retract`).

---

## [0.1.0] - 2026-02-15

Initial release.

- `cartan-core`: all 7 traits (`Manifold`, `Retraction`, `ParallelTransport`, `VectorTransport`, `Connection`, `Curvature`, `GeodesicInterpolation`), `CartanError` (6 variants), `Real = f64`.
- `cartan-manifolds`: `Euclidean<N>`, `Sphere<N>`, `SpecialOrthogonal<N>`, `SpecialEuclidean<N>`.
- `cartan-optim`: RGD, RCG, Frechet mean.
- `cartan-geo`: parameterised geodesics, curvature queries, Jacobi field integration.
- Integration test harness (`manifold_harness`, `matrix_harness`).
