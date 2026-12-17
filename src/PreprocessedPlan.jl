# =============================================================================
# Preprocessing held by a plan: each batch slice detrended and tapered under its own valid points.
# =============================================================================

"""
    PreprocessedPlan

A spectral plan that preprocesses every batch slice of a field before its inner plan transforms it, built by
`plan_spectrum(…; preprocess)`. A slice's invalid points (`valid` false, or a non-finite value where no `valid` is
given) weigh zero in its detrend fit, in its window's normalization and in the quadrature, which normalizes by the
measure of the slice's valid points: a slice's coefficients are those of the transform over its valid points alone.
The field itself is never written. The slices are preprocessed on the plan's execution backend, one task per slice range
on `ThreadedBackend` and on the device on `GPUBackend`; a plan divided among processes preprocesses them on the calling
process before it sends the shares.

Holds the inner plan, the [`Preprocess`](@ref) spec, the execution the slices are preprocessed on, the grid's per-point
quadrature weights and their total, the detrend basis past the constant (the centred trend coordinates for
`LinearDetrend`, none for `Demean`, `nothing` for `NoDetrend`), the window at the points (`nothing` for `NoWindow`), the
staging slices, each slice's normal-equation buffers on the host, and the padding: the padded staging an all-uniform grid
embeds its slices in, the factor `1/pad^D` a point grid scales them by, or none.
"""
struct PreprocessedPlan{P<:Plans.AbstractSpectralPlan, S<:Preprocess, X, R<:AbstractFloat, VW<:AbstractVector{R}, B,
                        TW, M<:AbstractMatrix, AG<:AbstractArray{R,3}, MC<:AbstractMatrix, PD} <:
       Plans.AbstractSpectralPlan
    inner::P
    spec::S
    exec::X
    weights::VW
    total::R
    basis::B
    taper::TW
    staging::M
    gram::AG
    rhs::MC
    pad::PD
end

# The padding a plan's slices pass through on their way to the inner plan, each holding the array that plan reads.
struct _NoPad{A<:AbstractArray}
    input::A         # the staging as (spatial…, batch…)
end
struct _PadEmbed{A<:AbstractArray, D<:AbstractArray, S<:AbstractArray}
    input::A         # (padded spatial…, batch…), zero outside the grid's own block
    block::D         # the grid's own block of `input`
    src::S           # the staging as (spatial…, batch…)
end
struct _PadScale{T<:AbstractFloat, A<:AbstractArray}
    factor::T        # 1/pad^D, the share of the padded measure the points carry
    input::A         # the staging as (points, batch…)
end

Plans.coefficient_size(pp::PreprocessedPlan) = Plans.coefficient_size(pp.inner)
Plans.coefficient_type(pp::PreprocessedPlan) = Plans.coefficient_type(pp.inner)
Plans.wavenumbers(pp::PreprocessedPlan) = Plans.wavenumbers(pp.inner)
Plans.close!(pp::PreprocessedPlan) = Plans.close!(pp.inner)

"""
    calculate_spectrum!(coeffs, plan::PreprocessedPlan, field[, valid]) -> ks_phys

Preprocess each batch slice of `field` into the plan's staging under that slice's valid points, those `valid` (shaped
like `field`) marks or else those whose value is finite, and transform the result with the inner plan. A slice with no
valid point raises.
"""
calculate_spectrum!(coeffs::AbstractArray, pp::PreprocessedPlan, field::AbstractArray) =
    _preprocessed_spectrum!(coeffs, pp, field, nothing)
function calculate_spectrum!(coeffs::AbstractArray, pp::PreprocessedPlan, field::AbstractArray, valid::AbstractArray{Bool})
    size(valid) == size(field) || throw(DimensionMismatch("valid is $(size(valid)); field is $(size(field))"))
    return _preprocessed_spectrum!(coeffs, pp, field, valid)
end

function _preprocessed_spectrum!(coeffs, pp::PreprocessedPlan, field::AbstractArray, valid)
    N, B = size(pp.staging)
    length(field) == N * B || throw(DimensionMismatch(
        "field holds $(length(field)) values; this plan preprocesses $B slice(s) of $N points — pass the matching " *
        "`batch=` to plan_spectrum"))
    (eltype(pp.staging) <: Real && eltype(field) <: Complex) && throw(ArgumentError(
        "this plan was built for a real field; build one for $(eltype(field)) to transform a complex field"))
    _preprocess_slices!(pp.exec, pp, field, valid)
    return calculate_spectrum!(coeffs, pp.inner, _placed!(pp.pad))
end

# =============================================================================
# One slice. Its sums over its valid points are its weights `Σ w`, its window's energy `Σ w τ²` and the normal equations
# `(Σ w φφᵀ) c = Σ w φ f` of its fit; its values are then `(f − φ·c)·q·τ`, `q` the window's unit mean square under the
# slice's weights times `total/Σw`, which turns the inner plan's quadrature over every point into the quadrature over the
# slice's valid ones. `φ` is a point's basis past the constant.
# =============================================================================

@inline _basis_at(::Nothing, _j) = ()
@inline _basis_at(Φ::Tuple, j) = map(x -> @inbounds(x[j]), Φ)
@inline _taper_at(::Nothing, _j, ::Type{R}) where {R} = one(R)
@inline _taper_at(τ::AbstractVector, j, _) = @inbounds τ[j]

# The normal equations' sums, the basis being the constant and the `D` coordinates of `Φ`: `G = Σ w φφᵀ` column-major in
# `K² = (D+1)²` values and `r = Σ w φ f` in `K`; `nothing` with no fit.
_moment_sums(::Nothing, ::Type, ::Type) = nothing
_moment_sums(::NTuple{D,AbstractVector}, ::Type{R}, ::Type{E}) where {D,R,E} =
    (ntuple(_ -> zero(R), Val((D + 1)^2)), ntuple(_ -> zero(E), Val(D + 1)))

@inline _moment_add(::Nothing, _φ, _w, _f) = nothing
@inline function _moment_add(sums::Tuple, φ::NTuple{D,Any}, w, f) where {D}
    G, r = sums
    K = D + 1
    φ1 = (one(w), φ...)
    return (ntuple(m -> G[m] + w * φ1[(m - 1) % K + 1] * φ1[(m - 1) ÷ K + 1], Val(K * K)),
            ntuple(a -> r[a] + (w * φ1[a]) * f, Val(K)))
end

# The fit's value at a point.
@inline _fit_at(_φ, ::Nothing) = false
@inline _fit_at(::Tuple{}, c::Tuple) = c[1]
@inline _fit_at(φ::NTuple{D,Any}, c::Tuple) where {D} = c[1] + sum(ntuple(d -> φ[d] * c[d + 1], Val(D)))

# A point's value as the inner plan reads it, `fit` the slice's `(c, q)`.
@inline function _prepared_value(ok, f, τ, fit, φ...)
    c, q = fit
    v = (f - _fit_at(φ, c)) * (q * τ)
    return ifelse(ok, v, zero(v))
end

# Slice `s`'s `(c, q)` from its sums, solved in its host buffers.
function _slice_fit!(pp::PreprocessedPlan{P, S0, X, R}, s::Int, Ws, num, sums) where {P, S0, X, R}
    Ws > 0 || throw(ArgumentError("slice $s has no valid point"))
    num > 0 || throw(ArgumentError("$(nameof(typeof(pp.spec.window))) has zero energy over slice $s's valid points"))
    c = _moment_solve!(view(pp.gram, :, :, s), view(pp.rhs, :, s), sums)
    return (c, pp.total / Ws / sqrt(num / Ws) * _pad_factor(pp.pad, R))
end

_moment_solve!(_G, _r, ::Nothing) = nothing
function _moment_solve!(Gv::AbstractMatrix, rv::AbstractVector, sums::Tuple{NTuple{M,Any},NTuple{K,Any}}) where {M,K}
    G, r = sums
    @inbounds for b in 1:K, a in 1:K
        Gv[a, b] = G[(b - 1) * K + a]
    end
    @inbounds for a in 1:K
        rv[a] = r[a]
    end
    _psd_solve!(Gv, rv, K)
    return ntuple(a -> @inbounds(rv[a]), Val(K))
end

# `G c = r` for the symmetric positive semidefinite `G` (its lower triangle), into `r`: an in-place Cholesky whose pivots
# at or below `K·eps` of the largest diagonal entry are dropped, their coefficients zero.
function _psd_solve!(G::AbstractMatrix{R}, r::AbstractVector, K::Int) where {R}
    dmax = zero(R)
    @inbounds for a in 1:K
        dmax = max(dmax, G[a, a])
    end
    tol = K * eps(R) * dmax
    @inbounds for a in 1:K
        d = G[a, a]
        for c in 1:(a - 1)
            d -= G[a, c]^2
        end
        if d <= tol
            for b in a:K
                G[b, a] = zero(R)
            end
            continue
        end
        L = sqrt(d)
        G[a, a] = L
        for b in (a + 1):K
            x = G[b, a]
            for c in 1:(a - 1)
                x -= G[b, c] * G[a, c]
            end
            G[b, a] = x / L
        end
    end
    @inbounds for a in 1:K
        L = G[a, a]
        if iszero(L)
            r[a] = zero(eltype(r))
            continue
        end
        x = r[a]
        for c in 1:(a - 1)
            x -= G[a, c] * r[c]
        end
        r[a] = x / L
    end
    @inbounds for a in K:-1:1
        L = G[a, a]
        if iszero(L)
            r[a] = zero(eltype(r))
            continue
        end
        x = r[a]
        for b in (a + 1):K
            x -= G[b, a] * r[b]
        end
        r[a] = x / L
    end
    return r
end

# ---- on the host: each slice in two passes over its points, the first staging its valid values ----

@inline _is_valid(::Nothing, field, k::Int) = @inbounds isfinite(field[k])
@inline _is_valid(valid::AbstractArray{Bool}, _field, k::Int) = @inbounds valid[k]

function _preprocess_slices!(exec::_HostExec, pp::PreprocessedPlan, field, valid)
    Reductions._split_sum!(exec, (), size(pp.staging, 2)) do _, slices
        for s in slices
            _preprocess_slice!(pp, field, valid, s)
        end
    end
    return pp.staging
end

function _preprocess_slice!(pp::PreprocessedPlan{P, S0, X, R}, field, valid, s::Int) where {P, S0, X, R}
    S, w, Φ, τ = pp.staging, pp.weights, pp.basis, pp.taper
    E = eltype(S)
    N = size(S, 1)
    o = (s - 1) * N
    Ws = num = zero(R)
    sums = _moment_sums(Φ, R, E)
    @inbounds for j in 1:N
        ok = _is_valid(valid, field, o + j)
        f = ifelse(ok, E(field[o + j]), zero(E))
        wj = ifelse(ok, w[j], zero(R))
        S[j, s] = f
        Ws += wj
        num += wj * _taper_at(τ, j, R)^2
        sums = _moment_add(sums, _basis_at(Φ, j), wj, f)
    end
    fit = _slice_fit!(pp, s, Ws, num, sums)
    @inbounds for j in 1:N
        S[j, s] = _prepared_value(_is_valid(valid, field, o + j), S[j, s], _taper_at(τ, j, R), fit, _basis_at(Φ, j)...)
    end
    return nothing
end

# ---- on a device: every slice's sums in one reduction over the points, the fits solved on the host, the values in one
# broadcast. Only the sums and the fits, a few numbers per slice, cross between the two. ----

# One point's terms of its slice's sums, `zero` at an invalid point, `E` the staging's element type.
struct _PointTerms{E, Z}
    zero::Z
end
_PointTerms{E}(z::Z) where {E, Z} = _PointTerms{E, Z}(z)

@inline function (t::_PointTerms{E})(ok, f, w, τ, φ...) where {E}
    ok || return t.zero
    return (w, w * τ^2, _moment_add(t.zero[3], φ, w, E(f)))
end

@inline _add_terms(a, b) = (a[1] + b[1], a[2] + b[2], _add_moments(a[3], b[3]))
@inline _add_moments(::Nothing, ::Nothing) = nothing
@inline _add_moments(a::Tuple, b::Tuple) = (map(+, a[1], b[1]), map(+, a[2], b[2]))

function _preprocess_slices!(exec::ComputationalBackends.AbstractGPUBackend, pp::PreprocessedPlan{P, S0, X, R}, field,
                             valid) where {P, S0, X, R}
    S, Φ = pp.staging, pp.basis
    E = eltype(S)
    F = _same_memory(S, field) ? reshape(field, size(S)) : _stage!(S, field)
    ok = _valid_points(S, F, valid)
    τ = _taper_points(pp.taper, R)
    φ = _basis_points(Φ)
    z = (zero(R), zero(R), _moment_sums(Φ, R, E))
    terms = Broadcast.instantiate(Broadcast.broadcasted(_PointTerms{E}(z), ok, F, pp.weights, τ, φ...))
    sums = Array(mapreduce(identity, _add_terms, terms; dims = 1, init = z))
    fits = [_slice_fit!(pp, s, sums[s]...) for _ in 1:1, s in axes(S, 2)]
    S .= _prepared_value.(ok, F, τ, _to_exec(exec, fits), φ...)
    return S
end

# Whether `a` lives in the memory of the plan's array `S`.
_same_memory(S::AbstractArray, a::AbstractArray) = typeof(similar(a, Bool, 0)) === typeof(similar(S, Bool, 0))

_valid_points(_S, F, ::Nothing) = Broadcast.broadcasted(isfinite, F)
_valid_points(S, _F, valid::AbstractArray{Bool}) =
    _same_memory(S, valid) ? reshape(valid, size(S)) : copyto!(similar(S, Bool), collect(Bool, valid))

_basis_points(::Nothing) = ()
_basis_points(Φ::Tuple) = Φ
_taper_points(::Nothing, ::Type{R}) where {R} = one(R)
_taper_points(τ::AbstractVector, _) = τ

# What the inner plan reads, and the factor the slices carry for it: the staging as it stands, or embedded in the padded
# block, or as points scaled by their share of the padded measure.
_placed!(p::_NoPad) = p.input
_placed!(p::_PadEmbed) = (p.block .= p.src; p.input)
_placed!(p::_PadScale) = p.input
_pad_factor(::Union{_NoPad,_PadEmbed}, ::Type{R}) where {R} = one(R)
_pad_factor(p::_PadScale, ::Type{R}) where {R} = R(p.factor)

# =============================================================================
# Building the plan.
# =============================================================================

# The transform's library tag and planning keywords, for a plan held across calls and for one built for a single call.
_for_reuse(t, _e) = (t, (;))
_for_one_call(t, e) = (_planned_library(t, e, false), _one_call(t))

# Where a plan's slices are preprocessed: on its own host or device backend, and for a plan divided among processes on
# the host backend of the calling one.
_preprocessing_execution(e::Union{_HostExec, ComputationalBackends.AbstractGPUBackend}) = e
_preprocessing_execution(e::ComputationalBackends.AbstractExecutionBackend) = _host_execution(_auto_exec(e))
_host_execution(e::_HostExec) = e
_host_execution(::ComputationalBackends.AbstractExecutionBackend) = ComputationalBackends.SerialBackend()

# The plan behind `plan_spectrum(…; preprocess)`: the inner plan built on the grid the padding leaves, at the mode
# counts it scales, transforming staging slices of the field's element type.
function _preprocessed_plan(planning::F, grid::FlowGeometries.Grids.AbstractGrid, ::Type{T}, ms::Tuple, transform, e,
                            batch::Tuple, spec::Preprocess, kwargs) where {F, T}
    R = real(float(T))
    E = float(T)
    N = prod(size(grid))
    B = prod(batch; init = 1)
    pe = _preprocessing_execution(e)
    w = collect(R, _fit_weights(grid, R; _quadrature_keywords(values(kwargs))...))
    total = zero(R)
    for j in 1:N
        total += w[j]
    end
    Φ = _detrend_basis(spec.detrend, grid, R, w)
    K = Φ === nothing ? 0 : length(Φ) + 1
    τ = spec.window isa NoWindow ? nothing : _window(grid, R, spec.window, w)
    staging = fill!(_alloc(pe, E, N, B), zero(E))
    gp = spec.pad == 1 ? grid : _padded_grid(grid, spec.pad)
    pad = _pad_staging(pe, grid, gp, staging, batch, spec.pad)
    msp = spec.pad == 1 ? ms : map(m -> max(1, round(Int, spec.pad * m)), ms)
    t, kw = planning(_resolve_transform(transform, gp, msp, e), e)
    inner = _plan_spectrum(t, e, gp, T, msp; batch = batch, kw..., _analysis_kwargs(t, kwargs)...)
    return PreprocessedPlan(inner, spec, pe, _to_exec(pe, w), total, _points_to_exec(pe, Φ), _points_to_exec(pe, τ),
        staging, zeros(R, K, K, B), zeros(E, K, B), pad)
end

_points_to_exec(_exec, ::Nothing) = nothing
_points_to_exec(exec, v::AbstractVector) = _to_exec(exec, v)
_points_to_exec(exec, vs::Tuple) = map(v -> _to_exec(exec, v), vs)

# The fit's basis per point past the constant: none for a mean, and for a linear trend the trend coordinates centred on
# their weighted means, which keeps the normal equations well conditioned.
_detrend_basis(::NoDetrend, _grid, ::Type, _w) = nothing
_detrend_basis(::Demean, _grid, ::Type, _w) = ()
function _detrend_basis(::LinearDetrend, grid, ::Type{R}, w::AbstractVector{R}) where {R}
    xs = _trend_coordinates(grid, R)
    W = sum(w)
    return map(x -> (xr = collect(R, x); xr .- sum(w .* xr) / W), xs)
end

# How the slices of `grid` reach the inner plan on `gp`, the grid `_padded_grid` gives for `pad > 1`.
function _pad_staging(exec, grid, gp, staging::AbstractMatrix, batch::Tuple, pad::Float64)
    pad == 1 && return _NoPad(reshape(staging, size(grid)..., batch...))
    return _pad_kind(exec, grid, gp, staging, batch, pad)
end

function _pad_kind(exec, grid, gp::FlowGeometries.Grids.AbstractStructuredGrid, staging::AbstractMatrix{E}, batch::Tuple,
                   ::Float64) where {E}
    input = fill!(_alloc(exec, E, size(gp)..., batch...), zero(E))
    return _PadEmbed(input, _grid_block(input, size(grid), batch), reshape(staging, size(grid)..., batch...))
end
_pad_kind(_exec, grid, gp, staging::AbstractMatrix, batch::Tuple, pad::Float64) =
    _PadScale(_point_share(grid, pad), reshape(staging, size(gp)..., batch...))

# A one-shot transform with a non-identity spec: a plan for this field's batch shape, executed once and released, its
# coefficients where the field lives.
function _preprocessed_once(grid, field::AbstractArray, ms::Tuple, transform, e, spec::Preprocess, kwargs)
    pp = _preprocessed_plan(_for_one_call, grid, eltype(field), ms, transform, e, Grids.field_batch_shape(grid, field),
        spec, kwargs)
    try
        coeffs = _allocate_coefficients_like(field, pp)
        return (coeffs, calculate_spectrum!(coeffs, pp, field))
    finally
        Plans.close!(pp)
    end
end

function _preprocessed_once!(coeffs::AbstractArray, grid, field::AbstractArray, ms::Tuple, transform, e,
                             spec::Preprocess, kwargs)
    pp = _preprocessed_plan(_for_one_call, grid, eltype(field), ms, transform, e, Grids.field_batch_shape(grid, field),
        spec, kwargs)
    try
        return calculate_spectrum!(coeffs, pp, field)
    finally
        Plans.close!(pp)
    end
end
