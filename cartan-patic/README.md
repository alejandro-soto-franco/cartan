# cartan-patic

Active liquid crystals of arbitrary rotational symmetry on Riemannian
3-manifolds.

## Order parameter

A p-atic state on `(M³, g)` is a section of the bundle associated to the spin
structure,

    Spin(M) ×_SU(2) (SU(2) / Ĥ),

with `Ĥ ⊂ SU(2)` the binary lift of the molecular point group `H ⊂ SO(3)`.
Since `SU(2)` is simply connected,

    π₁(SO(3)/H) ≅ Ĥ,

so defect charges live in the lift and are non-abelian beyond the cyclic case.
The state is stored as a rotor with amplitudes `(R, a)`. The tensor is a
single-valued function of the rotor and discards the lift that the rotor keeps.

`Cl⁺(2,0) ≅ ℂ` is abelian and `Cl⁺(3,0) ≅ ℍ` is not, so a two-dimensional
treatment does not transfer.

## Invariant order parameters

For each symmetry the order parameter is the harmonic tensor

    T(R, a) = ρ_m(R) T₀(a),

with `T₀` in the `Ĥ`-invariant subspace of `Symᵐ(ℝ³)`, found from the Reynolds
projector

    P = (1/|Ĥ|) Σ_{h ∈ Ĥ} ρ_m(h)

at the lowest degree `m` that separates cosets. No table per group is needed.

Every matrix is written in the Bombieri (apolar) inner product, in which
`x^a y^b z^c` has squared norm `a! b! c! / m!`. `SO(3)` acts orthogonally there
and does not act orthogonally in the monomial basis. `P` is therefore a
symmetric projector and its image is an eigenspace.

Measured separating degrees: 1 polar, 2 uniaxial and biaxial, 3 tetrahedral,
4 octahedral, 6 icosahedral.

## Energy

    F = Σ_v [ ½ aᵀA a + ⅓ C(a,a,a) + ¼ (aᵀB a)² ] + w Σ_e |T_u − T_v|²

with `B` symmetric positive definite, checked at construction: an indefinite
quartic form is unbounded below and is rejected. For one
amplitude the bulk is the Landau-de Gennes polynomial term for term.

Both terms are written in `T`, so the functional is invariant under the whole
stabiliser. The gradient along a stabiliser direction vanishes identically and
no projection step is needed.

## Flow

The state moves in `so(3)` and in the amplitudes, and rotor updates are a left
multiplication by `exp(−Δt ξ)`, which preserves `|R| = 1` to machine precision.
The discrete-gradient integrator satisfies

    E(xⁿ⁺¹) − E(xⁿ) = −Δt ‖ḡ‖²

exactly at every step size its solve reaches.

That identity applies to the gradient flow of `F` alone. The active stress is
not a gradient and injects energy, so in a coupled run `F` is not a Lyapunov
function. At a steady state the power the active force does on the flow equals
the viscous dissipation,

    f · u = η uᵀ K u,

and both sides are reported from every coupled step.

## Hydrodynamics

Velocity is a 1-cochain, pressure a 0-cochain:

    [ η K   B ] [u]   [f]
    [ Bᵀ    0 ] [p] = [0]

with `K = d₁ᵀ M₂ d₁` and `B = M₁ d₀`. By the Weitzenböck identity
`Δ = ∇*∇ + Ric`, the Hodge form of the viscous operator includes the
curvature coupling and no separate Ricci term is assembled.

Mass matrices are Whitney matrices, exact from

    ∫_T λ_a λ_b = V (1 + δ_ab) / 20,

with no quadrature error and no well-centredness requirement.

## Active stress

A rank-2 stress built linearly from a rank-`m` tensor needs exactly `m − 2`
derivatives:

    σ^active = ζ ∇^⊗(m−2) ⊙ T_m,     m ≥ 2
    σ^active = −ζ n ⊗ n,             m = 1

reducing to `−ζQ` at `m = 2`.

Here `m` is the harmonic degree of the invariant tensor.
It equals the symmetry order `p` for the dihedral family, where a `p`-atic has
`m = p`, and differs elsewhere: `Dicyclic<1>` has `m = 3`, `Cyclic<8>` has image order 4
and `m = 5` because its degree-4 invariant is also flip-invariant, and the
polyhedral groups have no symmetry order at all while having `m = 3, 4, 6`.
The counting is stated in `m` because `m` exists for every symmetry the crate
supports. `k`-atic and `p`-atic name the same object, and `p` is the
literature's letter for it.

The index counting is the one the passive reactive stress uses, and the linear
coupling of nematics is special to `p = 1, 2`. The literature leaves the general
active form open. The crate presents this as its own construction and cites only
the counting.

The force needs `m − 1` derivatives. Piecewise-linear data has one derivative
per cell and none at a vertex, so the cell gradients are averaged back to the
vertices. The result is a vertex field again and the operation composes: `m − 1`
applications supply any degree. The final divergence is taken exactly on each
cell, so the general path reproduces the direct degree-2 assembly.

## Defects

The gauge transition on an edge is the element of `π₁` best aligning the two
frames, and the holonomy around a triangle is the charge of the line piercing
it. It needs no threshold and no scalar order parameter.

A charge is a conjugacy class with a base point. Transport conjugates it and
fusion is path dependent. Whether `−1` is trivial depends on the symmetry: it is
contractible in `RP²` and not in `SU(2)/Ĥ`.

A line has no endpoints, so every tetrahedron has an even number of pierced
faces.

## Transport

The order parameter is advected semi-Lagrangian: each vertex traces back to
`x - u Δt` and the state there is interpolated barycentrically. Interpolation
is exact on affine data, so a field linear in space translates without
numerical diffusion.

Rotors cannot be averaged componentwise: the field is defined only up to `Ĥ` at
each vertex and the four rotors of one tetrahedron may lie in four different
fundamental domains. Each is aligned to the nearest vertex's representative
through the defect-group transition the detector uses, then averaged and
renormalised. Interpolating the invariant tensor is linear and safe but
discards the lift.

Transport and co-rotation together are the material derivative. A material
element turns at half the vorticity,

    R → exp(Δt ω / 2) R.

## Knots

Detected lines are ordered into curves by a walk on the dual graph, where two
pierced faces are adjacent when a tetrahedron contains both. The Gauss integral
is then evaluated exactly for polygonal curves by the solid-angle formula, so

    Lk(a, b) = (1/4π) Σ_ij Ω*(a_i, a_i+1, b_j, b_j+1)

is an integer up to round-off, with no quadrature tolerance. Writhe is the same
integral of a curve with itself, skipping adjacent segments.

## Selection

The Freidlin–Wentzell quasipotential uses the geometric action

    S[φ] = ∫ ( |b| |dφ| − b · dφ ),

which is invariant under reparametrisation. The infimum runs over transit time
as well as path, and a fixed-time functional overestimates it. For `b = −∇U` the
result is `2 ΔU`; for `b = A x` it is `xᵀ Σ⁻¹ x` with `A Σ + Σ Aᵀ + 2I = 0`.

Recurrent sets are the strongly connected components of the digraph the drift
induces, and attractors are the components with no outgoing edge.
