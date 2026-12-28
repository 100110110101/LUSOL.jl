# LUSOL

[![CI](https://github.com/100110110101/LUSOL.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/100110110101/LUSOL.jl/actions/workflows/CI.yml)
[![Coverage](https://codecov.io/gh/100110110101/LUSOL.jl/branch/master/graph/badge.svg)](https://codecov.io/gh/100110110101/LUSOL.jl)

A Julia wrapper for the Fortran 90 sparse LU factorization and rank-1 / column update library [**LUSOL latest Version by Jacob Williams**](https://github.com/jacobwilliams/lusol/) (originally developed by Michael Saunders, Philip Gill, and Walter Murray at Stanford SOL [**LUSOL early versions**](https://web.stanford.edu/group/SOL/software/lusol/)), powered cross-platform by [**LUSOL_jll**](https://github.com/JuliaBinaryWrappers/LUSOL_jll.jl).

`LUSOL.jl` provides a familiar `LinearAlgebra`-compatible interface (`F.L`, `F.U`, `F.p`, `F.q`, `F.Rs`, `F \ b`, `ldiv!`, `mul!`) alongside fast in-place and out-of-place factor updates (`singlecolumnupdate!`, `lowrankupdate!`) and $\mathcal{O}(\text{nnz})$ zero-refactorization converters for existing `UMFPACK`, `CHOLMOD`, `KLU.jl`, and `PureKLU.jl` factorizations.

## Installation

Install `LUSOL.jl` from the Julia General Registry via the package manager (`]`):

```julia
pkg> add LUSOL
```

## Quick Start

### 1. Sparse LU Factorization & Linear Solves

`LUSOL.lu` computes a sparse LU factorization $A[p, q] = L \cdot U$ and integrates with Julia's standard `LinearAlgebra` API:

```julia
using LUSOL, SparseArrays, LinearAlgebra

A = sprand(100, 100, 0.05) + 5I
b = rand(100)

F = LUSOL.lu(A)

# Solve linear systems (vector or multi-RHS matrix)
x = F \ b
ldiv!(F, copy(b))          # in-place solve
y = F * x                  # matrix-vector product via L * U

# Inspect factors and permutations (lazy extraction)
L, U, p, q, Rs = F
@assert F.L * F.U ≈ (F.Rs .* A)[F.p, F.q]
```

### 2. Fast Column & Low-Rank Updates

Update an existing factorization without re-factorizing from scratch:

```julia
# Replace column j of A: A[:, j] = anew
j = 10
anew = sprand(100, 0.1)
F_col = LUSOL.singlecolumnupdate(F, j, anew)   # returns updated copy
LUSOL.singlecolumnupdate!(F, j, anew)          # updates F in-place

# Symmetric rank-1 / low-rank update: A ← A + C * C'
c = sprand(100, 0.1)
F_lr = LUSOL.lowrankupdate(F, c)         # returns updated copy
LUSOL.lowrankupdate!(F, c)               # updates F in-place
```

### 3. Seamless Interoperability with UMFPACK, CHOLMOD & KLU

Already have a factorization from `LinearAlgebra.lu` (`UmfpackLU`), `cholesky` / `ldlt` (`CHOLMOD.Factor`), `KLU.jl`, or `PureKLU.jl`? Pass it directly to `LUSOL.lu`, `LUSOL.singlecolumnupdate`, or `LUSOL.lowrankupdate` to convert its factors in $\mathcal{O}(\text{nnz})$ time without re-factorizing $A$:

```julia
# From Julia stdlib UMFPACK or CHOLMOD
F_umf  = LinearAlgebra.lu(A)
F_chol = LinearAlgebra.cholesky(A' * A + 5I)

F_updated_1 = LUSOL.singlecolumnupdate(F_umf, j, anew)
F_updated_2 = LUSOL.lowrankupdate(F_chol, c)

# Via automatic Package Extensions when KLU or PureKLU is loaded
using KLU
F_klu = KLU.klu(A)
F_updated_3 = LUSOL.singlecolumnupdate(F_klu, j, anew)
```

## Exported Functions

* `LUSOL.lu(A; check=true, kwargs...)` / `LUSOL.lu(F; kwargs...)`
* `LUSOL.singlecolumnupdate(F, j, anew; kwargs...)` & `LUSOL.singlecolumnupdate!(F, j, anew)`
* `LUSOL.lowrankupdate(F, C; kwargs...)` & `LUSOL.lowrankupdate!(F, C)`

## Acknowledgments

* Underlying Fortran 90 implementation by [Jacob Williams (`jacobwilliams/lusol`)](https://github.com/jacobwilliams/lusol), based on the original Stanford SOL LUSOL package by Michael A. Saunders et al.
