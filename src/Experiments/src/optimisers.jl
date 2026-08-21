abstract type OptimiserType end

# Optimisers.jl doesn't ship an exact equivalent of Flux's `ExpDecay` (a chainable rule that
# multiplies the update by `decay^(step ÷ decay_step)`), so it's reimplemented here as a
# plain Optimisers.jl rule and composed the same way Flux did, via a chain: the main rule
# (Descent/Adam/RMSProp) followed by this one, so `materialize` keeps returning a single
# ready-to-use optimiser and train.jl doesn't need to know about the schedule at all.
struct ExpDecay <: Optimisers.AbstractRule
    decay::Float64
    decay_step::Int
end

Optimisers.init(::ExpDecay, x::AbstractArray) = 1
function Optimisers.apply!(o::ExpDecay, state::Int, x::AbstractArray, dx)
    factor = o.decay^(state ÷ o.decay_step)
    return state + 1, dx .* factor
end

function with_decay(opt, decay_every::Int, decay::Real, max_iter::Int)
    decay_every == 0 && return opt
    return Optimisers.OptimiserChain(opt, ExpDecay(decay, decay_every * max_iter))
end

@kwdef struct OptDescent <: OptimiserType
    eta::Float64 = 0.1
    decay_every::Int = 5
    decay::Float64 = 0.8
end

parse_type(::Val{:OptDescent}) = OptDescent
function materialize(o::OptDescent, max_iter::Int)
    return with_decay(Optimisers.Descent(o.eta), o.decay_every, o.decay, max_iter)
end

@kwdef struct OptADAM <: OptimiserType
    eta::Float64 = 0.001
    beta1::Float64 = 0.9
    beta2::Float64 = 0.999
    decay_every::Int = 5
    decay::Float64 = 0.8
end

parse_type(::Val{:OptADAM}) = OptADAM
function materialize(o::OptADAM, max_iter::Int)
    opt = Optimisers.Adam(o.eta, (o.beta1, o.beta2))
    return with_decay(opt, o.decay_every, o.decay, max_iter)
end

@kwdef struct OptRMSProp <: OptimiserType
    eta::Float64 = 0.001
    rho::Float64 = 0.9
    decay_every::Int = 5
    decay::Float64 = 0.8
end

parse_type(::Val{:OptRMSProp}) = OptRMSProp
function materialize(o::OptRMSProp, max_iter::Int)
    opt = Optimisers.RMSProp(o.eta, o.rho)
    return with_decay(opt, o.decay_every, o.decay, max_iter)
end
