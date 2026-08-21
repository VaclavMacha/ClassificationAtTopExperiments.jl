abstract type LossType end

# ------------------------------------------------------------------------------------------
# Every loss below is `materialize`d into a `(; prepare, loss_fn)` pair, replacing the old
# single `loss(y, s, pars)` closure:
#
#   - `prepare(model, ps, st, x, y, inds, epoch, dev, cache) -> extra::Tuple` runs an
#     INFERENCE-ONLY forward pass (test mode, no gradient) to compute whatever threshold/λ a
#     loss needs — e.g. PatMatNP's quantile threshold, DelayedPatMatNP's buffer-derived λ — via
#     ordinary host-side root-finding/sorting. The root-finding/sorting itself is *not*
#     traced/compiled: none of the Roots.jl bisection or partialsortperm calls involved are
#     representable inside a Reactant-compiled region, and there's no need for them to be — see
#     the vendored surrogate math below, validated end-to-end against a Flux+Zygote reference
#     throughout this session's earlier work in lux_prototype/. The forward pass that produces
#     the scores those host-side computations operate on, though, DOES need `dev`/`cache` — see
#     `forward_scores` below.
#   - `loss_fn(model, ps, st, (x, y, extra...)) -> (loss_val, st_new, stats)` is the plain,
#     Reactant/Enzyme-compilable objective passed to `Lux.Training.compute_gradients`. Where a
#     loss needs a threshold with a nonzero gradient contribution (PatMat's implicit-function
#     threshold, TopPush's arg-max threshold, DelayedPatMatNP's λ-weighted correction), the
#     `extra` tuple carries a precomputed *correction vector* built so that
#     `sum(correction .* scores)` has the exact right gradient w.r.t. `scores` by construction
#     (an affine/linear stand-in for the true implicit-function derivative) — this reproduces
#     the original code's custom `ChainRulesCore.rrule`/`Zygote.@adjoint` threshold gradients
#     without needing any non-traceable code inside the compiled region.
#
# `loss_fn` never uses closures over `extra`-tuple values — everything travels through the
# data argument. Wrapping a value in a closure instead of the data tuple was found to corrupt
# Enzyme's activity analysis when many differently-shaped closures get compiled across a long
# training run (see the loss-verification work earlier this session); the data-tuple
# convention avoids that class of bug entirely.
#
# `materialize(o::LossType)` has no dependency on AccuracyAtTop.jl/AccuracyAtTopPrimal.jl —
# both are Julia 1.5/1.6-only (AccuracyAtTop.jl) or pull in Flux+Zygote transitively
# (AccuracyAtTopPrimal.jl), incompatible with this migration's goals; their math (hinge/
# quadratic surrogates, threshold-finding) is vendored directly below instead.
# ------------------------------------------------------------------------------------------

regularizer(x::AbstractArray) = sum(abs2, x)
regularizer(x::Union{NamedTuple,Tuple}) = sum(regularizer, x; init=0.0f0)
regularizer(::Any) = 0.0f0

# `dev`/`cache` route this through `train.jl`'s memoized `Reactant.@compile`d forward pass
# (`compiled_forward`) rather than a raw eager `Lux.apply`: on GPU, `x`/`ps`/`st` are
# device-resident `ConcretePJRTArray`s, and an eager (uncompiled) Lux.apply falls back to
# NNlib's generic CPU-oriented `im2col!` conv algorithm, which does scalar `getindex` on the
# array — disallowed outright for `ConcretePJRTArray` (`ERROR: Scalar indexing is disallowed`),
# unlike e.g. CuArray which merely warns. `dev === identity` (CPU/Enzyme) bypasses compilation
# entirely, same as `compiled_forward` itself.
forward_scores(model, ps, st, x, dev, cache) = vec(Array(compiled_forward(model, x, ps, st, dev, cache)))

function fnr_masked(y, scores, t, surrogate)
    is_pos = vec(y) .> 0.5f0
    return sum(surrogate.(t .- scores) .* is_pos) / (sum(is_pos) + 1f-6)
end

function fpr_masked(y, scores, t, surrogate)
    is_neg = vec(y) .< 0.5f0
    return sum(surrogate.(scores .- t) .* is_neg) / (sum(is_neg) + 1f-6)
end

# ------------------------------------------------------------------------------------------
# Surrogates (vendored from AccuracyAtTopPrimal.jl's utilities.jl) plus their derivatives,
# needed for the closed-form implicit-threshold-gradient correction below.
# ------------------------------------------------------------------------------------------
hinge(x, ϑ=1.0f0) = max(zero(x), 1 + ϑ * x)
dhinge(x, ϑ=1.0f0) = ifelse(1 + ϑ * x > 0, ϑ, zero(x))
quadratic(x, ϑ=1.0f0) = max(zero(x), 1 + ϑ * x)^2
dquadratic(x, ϑ=1.0f0) = ifelse(1 + ϑ * x > 0, 2ϑ * (1 + ϑ * x), zero(x))
softplus_(x) = log1p(exp(-abs(x))) + max(x, zero(x))
sigmoid_(x) = 1 / (1 + exp(-x))

function surrogate_pair(name::String, ϑ=1.0f0)
    name == "Hinge" && return (x -> hinge(x, ϑ)), (x -> dhinge(x, ϑ))
    name == "Quadratic" && return (x -> quadratic(x, ϑ)), (x -> dquadratic(x, ϑ))
    name == "Softplus" && return softplus_, sigmoid_
    error("unknown surrogate $name")
end

# ------------------------------------------------------------------------------------------
# CrossEntropy
# ------------------------------------------------------------------------------------------
@kwdef struct CrossEntropy <: LossType
    λ::Float64 = 1e-3
    ϵ::Float64 = 0.5
end

parse_type(::Val{:CrossEntropy}) = CrossEntropy

stable_logit_bce(logit, y) = max(logit, zero(logit)) - logit * y + log1p(exp(-abs(logit)))
wce_aggregation(y, ℓ, ϵ) = mean(ϵ .* y .* ℓ .+ (1 - ϵ) .* (1 .- y) .* ℓ)

function materialize(o::CrossEntropy)
    ϵ, λ = Float32(o.ϵ), Float32(o.λ)
    prepare(model, ps, st, x, y, inds, epoch, dev, cache) = ()

    function loss_fn(model, ps, st, (x, y))
        logits, st_new = Lux.apply(model, x, ps, st)
        ℓ = stable_logit_bce.(logits, y)
        loss = λ / 2 * regularizer(ps) + wce_aggregation(y, ℓ, ϵ)
        return loss, st_new, (;)
    end
    return (; prepare, loss_fn)
end

# ------------------------------------------------------------------------------------------
# ECM
# ------------------------------------------------------------------------------------------
@kwdef struct ECM <: LossType
    λ::Float64 = 1e-3
end

parse_type(::Val{:ECM}) = ECM

function materialize(o::ECM)
    λ = Float32(o.λ)
    prepare(model, ps, st, x, y, inds, epoch, dev, cache) = ()

    function loss_fn(model, ps, st, (x, y))
        s, st_new = Lux.apply(model, x, ps, st)
        scores = vec(s)
        is_pos = vec(y) .> 0.5f0
        mn = sum(scores .* is_pos) / (sum(is_pos) + 1f-6)
        is_neg = .!is_pos
        val = sum(softplus_.(scores .- mn) .* is_neg) / (sum(is_neg) + 1f-6)
        loss = λ / 2 * regularizer(ps) + val
        return loss, st_new, (;)
    end
    return (; prepare, loss_fn)
end

# ------------------------------------------------------------------------------------------
# PatMat and PatMatNP
# ------------------------------------------------------------------------------------------
abstract type AbstractPatMat <: LossType end

@kwdef struct PatMat <: AbstractPatMat
    τ::Float64 = 0.01
    λ::Float64 = 1e-3
    surrogate::String = "Hinge"
    ϑ::Float64 = 1
end

@kwdef struct PatMatNP <: AbstractPatMat
    τ::Float64 = 0.01
    λ::Float64 = 1e-3
    surrogate::String = "Hinge"
    ϑ::Float64 = 1
end

parse_type(::Val{:PatMat}) = PatMat
parse_type(::Val{:PatMatNP}) = PatMatNP

# Closed-form implicit-function threshold gradient (vendored from AccuracyAtTopPrimal.jl's
# thresholds.jl `find_threshold` for `PatMat`/`PatMatNP`): the quantile-constraint threshold
# `t` solving `mean(surrogate.(scores[idx_pool] .- t)) == τ` has ∂t/∂scores computable in
# closed form (two directional derivatives of the constraint, evaluated at the converged `t`)
# without needing to differentiate through the root-finding itself.
function quantile_threshold_and_correction(τ, idx_pool, scores, surrogate_fn, dsurrogate_fn)
    s = Float64.(scores[idx_pool])
    f(t) = mean(surrogate_fn.(s .- t)) - τ
    t0 = quantile(s, 1 - τ)
    t = try
        Float32(find_zero(f, t0, Roots.Order1()))
    catch
        lo, hi = t0 - 20, t0 + 20
        Float32(find_zero(f, (lo, hi), Roots.Bisection()))
    end

    n = length(s)
    dq = dsurrogate_fn.(Float32.(s) .- t)
    grad_t = -mean(dq)
    Δt_s = zeros(Float32, length(scores))
    Δt_s[idx_pool] .= (dq ./ n) ./ (-grad_t)
    return t, Δt_s
end

function materialize(o::AbstractPatMat)
    τ, λ, ϑ = Float32(o.τ), Float32(o.λ), Float32(o.ϑ)
    l1, _ = surrogate_pair(o.surrogate, 1.0f0)
    l2, dl2 = surrogate_pair(o.surrogate, ϑ)
    negatives_only = isa(o, PatMatNP)

    function prepare(model, ps, st, x, y, inds, epoch, dev, cache)
        scores0 = forward_scores(model, ps, st, x, dev, cache)
        y = Array(y)  # host copy — `findall`/broadcasts below are eager, not Reactant-compiled
        idx_pool = negatives_only ? findall(==(0.0f0), vec(y)) : collect(1:length(scores0))
        t, Δt_s = quantile_threshold_and_correction(τ, idx_pool, scores0, l2, dl2)
        t_offset = Float32(t - sum(Δt_s .* scores0))
        return (t_offset, Δt_s)
    end

    function loss_fn(model, ps, st, (x, y, t_offset, Δt_s))
        logits, st_new = Lux.apply(model, x, ps, st)
        scores = vec(logits)
        t_diff = t_offset + sum(Δt_s .* scores)
        loss = λ / 2 * regularizer(ps) + fnr_masked(y, scores, t_diff, l1)
        return loss, st_new, (;)
    end
    return (; prepare, loss_fn)
end

# ------------------------------------------------------------------------------------------
# Delayed PatMatNP — the real, dataset-spanning buffer (not the batch-only simplification
# used during earlier prototyping). `buffer_init!` is called once per epoch by train.jl;
# `buffer_update!`/`buffer_extract` are called from `prepare` below, using the current batch's
# dataset-relative indices to keep a host-side, all-epoch-so-far score buffer up to date.
# ------------------------------------------------------------------------------------------
const DELAYED_LABELS = Ref{Vector{Float32}}(Float32[])
const DELAYED_SCORES = Ref{Vector{Float32}}(Float32[])
const CURRENT_EPOCH = Ref{Int}(0)

function buffer_init!(y; epoch::Int=-1)
    epoch >= 0 && (CURRENT_EPOCH[] = epoch)
    DELAYED_LABELS[] = Float32.(vec(y))
    DELAYED_SCORES[] = fill(Inf32, length(y))
    return nothing
end

function buffer_update!(inds, s)
    isempty(inds) && return nothing
    DELAYED_SCORES[][vec(inds)] .= vec(s)
    return nothing
end

function buffer_extract()
    touched = .!isinf.(DELAYED_SCORES[])
    return DELAYED_LABELS[][touched], DELAYED_SCORES[][touched]
end

# Vendored/adapted from losses.jl's original `fp`/`fn`/`find_threshold`/`delayed_loss_pullback`:
# `t₀` solves `mean(softplus.(s_all[negatives] .- t)) == τ` (host-side bisection), and `λ` is the
# Lagrange-multiplier-like weight from the paper's Eq. (delated_lambda),
# `λ = (1/npos Σ_pos l'(t-s_i)) / (1/nneg Σ_neg l'(s_i-t))`, computed from the FULL buffer.
#
# Both `t0`/`λ` travel as frozen (stop-gradient) SCALARS into `loss_fn`, which applies the real
# `softplus` surrogate to freshly-computed (non-linearized) scores via the same `fnr_masked`/
# `fpr_masked` helpers `PatMat`/`Grill` already use — `loss = fnr_masked(...) + λ*fpr_masked(...)`
# — reproducing the paper's stated "gradient of the usual weighted loss" equivalence directly
# (verified by hand: differentiating this expression w.r.t. θ, holding t/λ constant, gives back
# exactly the paper's boxed gradient formula, term for term). This replaces an earlier version of
# this code that instead differentiated a synthetic affine dot product `sum(correction .* scores)`
# — mathematically equivalent in GRADIENT (same chain-rule result), but whose numeric VALUE was a
# meaningless raw-logit-scaled proxy rather than an actual bounded loss, making training
# diagnostics (the reported "loss") uninterpretable and prone to reporting huge numbers under
# ordinary training even when the underlying gradient itself was unremarkable.
#
# `+ 1f-6` guards the denominator of `λ` against blow-up as training pushes negatives further
# below the threshold (correct, expected behavior — the whole point of training — but it shrinks
# `sigmoid.(s_all .- t0)` for those negatives toward 0, shrinking the denominator toward 0 in
# turn). `λ_max` (a per-loss config field, see `DelayedPatMatNP`/`AdaptiveDelayedPatMatNP` below)
# additionally hard-caps `λ`, a standard safeguard for Lagrangian-multiplier-style weights — the
# paper's own Fig. 9 notes `λ` can swing over three orders of magnitude during training.
function delayedpatmat_threshold_and_lambda(τ, y_all, s_all, λ_max)
    is_pos_all = y_all .> 0.5f0
    is_neg_all = .!is_pos_all
    s0 = Float64.(s_all[is_neg_all])
    f(t) = mean(softplus_.(s0 .- t)) - τ
    t0 = Float32(find_zero(f, (-1.0f6, 1.0f6), Roots.Bisection()))

    npos_all, nneg_all = sum(is_pos_all), sum(is_neg_all)
    num = sum(ifelse.(is_pos_all, sigmoid_.(t0 .- s_all) ./ npos_all, 0.0f0))
    den = sum(ifelse.(is_neg_all, sigmoid_.(s_all .- t0) ./ nneg_all, 0.0f0)) + 1.0f-6
    λ = clamp(num / den, 0.0f0, λ_max)
    return t0, λ
end

function _delayed_prepare(τ, λ_max, model, ps, st, x, y, inds, dev, cache)
    scores0 = forward_scores(model, ps, st, x, dev, cache)
    y_host = vec(Array(y))  # host copy — everything below is eager host-side code (bisection,
    # buffer bookkeeping), not a Reactant-compiled region; broadcasting a device-resident
    # `ConcretePJRTArray` against plain host `Array`s here (as `y` would be if left untouched)
    # falls back to scalar `getindex` on the device array, which `ConcretePJRTArray` disallows.
    buffer_update!(inds, scores0)
    y_all, s_all = buffer_extract()
    isempty(y_all) && ((y_all, s_all) = (y_host, scores0))  # cold-start fallback: buffer empty
    t0, λ = delayedpatmat_threshold_and_lambda(τ, y_all, s_all, λ_max)
    return (t0, λ)
end

function _delayed_loss_fn(model, ps, st, (x, y, t, λ); λreg)
    logits, st_new = Lux.apply(model, x, ps, st)
    scores = vec(logits)
    loss = λreg / 2 * regularizer(ps) + fnr_masked(y, scores, t, softplus_) + λ * fpr_masked(y, scores, t, softplus_)
    return loss, st_new, (;)
end

@kwdef struct DelayedPatMatNP <: AbstractPatMat
    τ::Float64 = 0.01
    λ::Float64 = 1e-3
    λ_max::Float64 = Inf
end

parse_type(::Val{:DelayedPatMatNP}) = DelayedPatMatNP

function materialize(o::DelayedPatMatNP)
    τ, λreg, λ_max = Float32(o.τ), Float32(o.λ), Float32(o.λ_max)
    function prepare(model, ps, st, x, y, inds, epoch, dev, cache)
        return _delayed_prepare(τ, λ_max, model, ps, st, x, y, inds, dev, cache)
    end
    loss_fn(model, ps, st, data) = _delayed_loss_fn(model, ps, st, data; λreg)
    return (; prepare, loss_fn)
end

@kwdef struct AdaptiveDelayedPatMatNP <: AbstractPatMat
    τ::Float64 = 0.01
    epochs::Vector{Int} = []
    τs::Vector{Float64} = []
    λ::Float64 = 1e-3
    λ_max::Float64 = Inf
end

parse_type(::Val{:AdaptiveDelayedPatMatNP}) = AdaptiveDelayedPatMatNP

function materialize(o::AdaptiveDelayedPatMatNP)
    τ = Float32(o.τ)
    epochs = sort(o.epochs)
    τs = Dict(epoch_max => Float32(τi) for (epoch_max, τi) in zip(o.epochs, o.τs))
    λreg = Float32(o.λ)
    λ_max = Float32(o.λ_max)

    function find_tau(epoch)
        for epoch_max in epochs
            epoch <= epoch_max && return τs[epoch_max]
        end
        return τ
    end

    function prepare(model, ps, st, x, y, inds, epoch, dev, cache)
        return _delayed_prepare(find_tau(epoch), λ_max, model, ps, st, x, y, inds, dev, cache)
    end
    loss_fn(model, ps, st, data) = _delayed_loss_fn(model, ps, st, data; λreg)
    return (; prepare, loss_fn)
end

# ------------------------------------------------------------------------------------------
# TopPush, TopPushK, TopMeanK, TauFPL — same one-hot/K-hot affine-correction trick as
# PatMat/PatMatNP above, generalized: threshold = mean of the top-K scores from some index
# pool, Δt_s = 1/K on those K indices (vendored from AccuracyAtTopPrimal.jl's TopPush/
# TopPushK/TopMean/τFPL threshold structs).
# ------------------------------------------------------------------------------------------
abstract type AbstractTopPush <: LossType end

@kwdef struct TopPush <: AbstractTopPush
    λ::Float64 = 1e-3
    surrogate::String = "Hinge"
end

@kwdef struct TopPushK <: AbstractTopPush
    K::Int = 5
    λ::Float64 = 1e-3
    surrogate::String = "Hinge"
end

@kwdef struct TopMeanK <: AbstractTopPush
    τ::Float64 = 0.01
    λ::Float64 = 1e-3
    surrogate::String = "Hinge"
end

@kwdef struct TauFPL <: AbstractTopPush
    τ::Float64 = 0.01
    λ::Float64 = 1e-3
    surrogate::String = "Hinge"
end

parse_type(::Val{:TopPush}) = TopPush
parse_type(::Val{:TopPushK}) = TopPushK
parse_type(::Val{:TopMeanK}) = TopMeanK
parse_type(::Val{:TauFPL}) = TauFPL

function topk_threshold_and_correction(idx_pool, scores, K)
    s = scores[idx_pool]
    ind = partialsortperm(s, 1:K; rev=true)
    Δt_s = zeros(Float32, length(scores))
    Δt_s[idx_pool[ind]] .= 1.0f0 / K
    return Float32(sum(s[ind]) / K), Δt_s, idx_pool[ind]
end

function _topk_selector(o::TopPush)
    return (y, scores) -> topk_threshold_and_correction(findall(==(0.0f0), vec(y)), scores, 1)
end
function _topk_selector(o::TopPushK)
    K = o.K
    return (y, scores) -> topk_threshold_and_correction(findall(==(0.0f0), vec(y)), scores, K)
end
function _topk_selector(o::TauFPL)
    τ = Float32(o.τ)
    return function (y, scores)
        neg = findall(==(0.0f0), vec(y))
        K = floor(Int, τ * length(neg)) + 1
        return topk_threshold_and_correction(neg, scores, K)
    end
end
function _topk_selector(o::TopMeanK)
    τ = Float32(o.τ)
    return function (y, scores)
        K = floor(Int, τ * length(scores)) + 1
        return topk_threshold_and_correction(collect(1:length(scores)), scores, K)
    end
end

function materialize(o::AbstractTopPush)
    λ = Float32(o.λ)
    l, _ = surrogate_pair(o.surrogate, 1.0f0)
    selector = _topk_selector(o)

    function prepare(model, ps, st, x, y, inds, epoch, dev, cache)
        scores0 = forward_scores(model, ps, st, x, dev, cache)
        y = Array(y)  # host copy — `selector` runs eager host-side `findall`, not compiled
        t, Δt_s, _ = selector(y, scores0)
        t_offset = Float32(t - sum(Δt_s .* scores0))
        return (t_offset, Δt_s)
    end

    function loss_fn(model, ps, st, (x, y, t_offset, Δt_s))
        logits, st_new = Lux.apply(model, x, ps, st)
        scores = vec(logits)
        t_diff = t_offset + sum(Δt_s .* scores)
        loss = λ / 2 * regularizer(ps) + fnr_masked(y, scores, t_diff, l)
        return loss, st_new, (;)
    end
    return (; prepare, loss_fn)
end

# ------------------------------------------------------------------------------------------
# Grill and GrillNP — threshold is a plain quantile with a fully stop-gradient rule (matching
# AccuracyAtTopPrimal.jl's Grill/GrillNP: Δt_s = zero(scores)), so no correction vector is
# needed — `t` alone travels through the data tuple as a constant.
# ------------------------------------------------------------------------------------------
abstract type AbstractGrill <: LossType end

@kwdef struct Grill <: AbstractGrill
    τ::Float64 = 0.1
    λ::Float64 = 1e-3
    surrogate::String = "Hinge"
end

@kwdef struct GrillNP <: AbstractGrill
    τ::Float64 = 0.1
    λ::Float64 = 1e-3
    surrogate::String = "Hinge"
end

parse_type(::Val{:Grill}) = Grill
parse_type(::Val{:GrillNP}) = GrillNP

function materialize(o::AbstractGrill)
    τ, λ = Float32(o.τ), Float32(o.λ)
    l, _ = surrogate_pair(o.surrogate, 1.0f0)
    negatives_only = isa(o, GrillNP)

    function prepare(model, ps, st, x, y, inds, epoch, dev, cache)
        scores0 = forward_scores(model, ps, st, x, dev, cache)
        y = Array(y)  # host copy — `findall` below is eager, not Reactant-compiled
        pool = negatives_only ? scores0[findall(==(0.0f0), vec(y))] : scores0
        t = Float32(quantile(Float64.(pool), 1 - τ))
        return (t,)
    end

    function loss_fn(model, ps, st, (x, y, t))
        logits, st_new = Lux.apply(model, x, ps, st)
        scores = vec(logits)
        loss = λ / 2 * regularizer(ps) + fnr_masked(y, scores, t, l) + fpr_masked(y, scores, t, l)
        return loss, st_new, (;)
    end
    return (; prepare, loss_fn)
end

# ------------------------------------------------------------------------------------------
# DeepTopPush / DeepTopPushCross — threshold = max negative score, exactly TopPush's math
# (K=1). The "enhanced mini-batch" mechanism (carrying the hardest negative over into the next
# batch) is driven by `loaders.jl`'s `BatchLoader.buffer` callback, wired here via
# `LAST_ENHANCE_INDS`/`buffer_inds`/`update_enhance_inds!` — a direct replacement for
# AccuracyAtTop.jl's `buffer_inds`/`update_buffer!` (dropped as a dependency, see module
# docstring), storing the *batch-local* index/indices of the sample(s) to carry forward.
# ------------------------------------------------------------------------------------------
const LAST_ENHANCE_INDS = Ref{Vector{Int}}(Int[])
buffer_inds() = copy(LAST_ENHANCE_INDS[])
update_enhance_inds!(inds::AbstractVector{<:Integer}) = (LAST_ENHANCE_INDS[] = collect(inds); nothing)
update_enhance_inds!(ind::Integer) = update_enhance_inds!([ind])

abstract type AbstractDeepTopPush <: LossType end

@kwdef struct DeepTopPush <: AbstractDeepTopPush
    λ::Float64 = 1e-3
    surrogate::String = "Hinge"
end

parse_type(::Val{:DeepTopPush}) = DeepTopPush

function materialize(o::DeepTopPush)
    λ = Float32(o.λ)
    l, _ = surrogate_pair(o.surrogate, 1.0f0)

    function prepare(model, ps, st, x, y, inds, epoch, dev, cache)
        scores0 = forward_scores(model, ps, st, x, dev, cache)
        y = Array(y)  # host copy — `findall` below is eager, not Reactant-compiled
        t, Δt_s, hard_inds = topk_threshold_and_correction(findall(==(0.0f0), vec(y)), scores0, 1)
        update_enhance_inds!(hard_inds)
        t_offset = Float32(t - sum(Δt_s .* scores0))
        return (t_offset, Δt_s)
    end

    function loss_fn(model, ps, st, (x, y, t_offset, Δt_s))
        logits, st_new = Lux.apply(model, x, ps, st)
        scores = vec(logits)
        t_diff = t_offset + sum(Δt_s .* scores)
        loss = λ / 2 * regularizer(ps) + fnr_masked(y, scores, t_diff, l)
        return loss, st_new, (;)
    end
    return (; prepare, loss_fn)
end

@kwdef struct DeepTopPushCross <: AbstractDeepTopPush
    λ::Float64 = 1e-3
    α::Float64 = 0.5
    surrogate::String = "Hinge"
end

parse_type(::Val{:DeepTopPushCross}) = DeepTopPushCross

function materialize(o::DeepTopPushCross)
    λ, α = Float32(o.λ), Float32(o.α)
    l, _ = surrogate_pair(o.surrogate, 1.0f0)

    function prepare(model, ps, st, x, y, inds, epoch, dev, cache)
        scores0 = forward_scores(model, ps, st, x, dev, cache)
        y = Array(y)  # host copy — `findall` below is eager, not Reactant-compiled
        t, Δt_s, hard_inds = topk_threshold_and_correction(findall(==(0.0f0), vec(y)), scores0, 1)
        update_enhance_inds!(hard_inds)
        t_offset = Float32(t - sum(Δt_s .* scores0))
        return (t_offset, Δt_s)
    end

    function loss_fn(model, ps, st, (x, y, t_offset, Δt_s))
        logits, st_new = Lux.apply(model, x, ps, st)
        scores = vec(logits)
        t_diff = t_offset + sum(Δt_s .* scores)
        wce = mean(stable_logit_bce.(scores, vec(y)))
        loss = λ / 2 * regularizer(ps) + α * wce + (1 - α) * fnr_masked(y, scores, t_diff, l)
        return loss, st_new, (;)
    end
    return (; prepare, loss_fn)
end

# ------------------------------------------------------------------------------------------
# MODE loss
#
# NOTE: the threshold `γ` (an eICDF quantile estimate over the batch's cover scores) is
# treated here as a stop-gradient constant, computed host-side in `prepare` exactly like
# Grill/GrillNP above, rather than differentiated through (as the original did, modulo the
# two known bugs found during the earlier paper-vs-code audit — a buffer index mismatch
# between cover-local and batch-local indices, and `number_of_covers` always being 0 due to a
# missing broadcast dot in train.jl). Both are fixed as a natural consequence of this rewrite:
# the enhancement indices are mapped back to batch-local positions before being stored (see
# `update_enhance_inds!` call below), and train.jl's `number_of_covers` computation uses `.==`.
# ------------------------------------------------------------------------------------------
@kwdef struct MODE <: LossType
    fpr::Float64 = 1e-3
end

parse_type(::Val{:MODE}) = MODE

function interp1d(x::AbstractVector, y::AbstractVector, xnew::Number)
    n = length(x)
    ϵ = eps(eltype(y))
    idx = clamp(searchsortedlast(x, xnew), 1, n - 1)
    x₁, x₂ = x[idx], x[idx+1]
    y₁, y₂ = y[idx], y[idx+1]
    slope = (y₂ - y₁) / (ϵ + (x₂ - x₁))
    return y₁ + slope * (xnew - x₁)
end

function init_y(nobs, number_of_covers)
    y = collect(range(1 / nobs, 1, nobs))
    number_of_covers > 0 && (y[end-1] = 1 - 1 / number_of_covers)
    return y
end

function eicdf(x, xnew, number_of_covers=0)
    x = sort(x)
    y = init_y(length(x), number_of_covers)
    return interp1d(y, x, xnew)
end

function materialize(o::MODE, number_of_covers::Integer)
    fpr = Float32(o.fpr)

    function prepare(model, ps, st, x, y, inds, epoch, dev, cache)
        scores0 = forward_scores(model, ps, st, x, dev, cache)
        y = Array(y)  # host copy — `findall` below is eager, not Reactant-compiled
        cover_idx = findall(==(0.0f0), vec(y))
        cover_logits = scores0[cover_idx]
        k = min(2, length(cover_idx))
        worst_local = partialsortperm(cover_logits, 1:k; rev=true)
        update_enhance_inds!(cover_idx[worst_local])
        γ = eicdf(Float64.(cover_logits), 1 - fpr, number_of_covers)
        return (Float32(γ),)
    end

    function loss_fn(model, ps, st, (x, y, γ))
        logits, st_new = Lux.apply(model, x, ps, st)
        scores = vec(logits)
        loss = fnr_masked(y, scores, γ, softplus_) + fpr_masked(y, scores, γ, softplus_)
        return loss, st_new, (;)
    end
    return (; prepare, loss_fn)
end
