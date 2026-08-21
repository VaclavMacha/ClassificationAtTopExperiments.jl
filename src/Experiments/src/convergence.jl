# Diagnostic tooling for studying DeepTopPush-style convergence: compares gradients computed
# from (a) a randomly sampled mini-batch, (b) a mini-batch with a specific "hard negative"
# forced in, and (c) a mini-batch built around the TRUE (full-negative-set) threshold sample —
# used to measure how much a mini-batch's max-negative threshold estimate diverges from the
# true dataset-wide one. Ported to the new `(model, ps, st)` / `topk_threshold_and_correction`
# interface; `AccuracyAtTop.DeepTopPush()`'s threshold-finding is replaced by the same
# `topk_threshold_and_correction(idx_pool, scores, 1)` helper `losses.jl`'s `DeepTopPush` loss
# itself is built on (K=1: threshold = max score among negatives).

function flatten_gradient(gs)
    out = Float32[]
    _flatten_gradient!(out, gs)
    return out
end
_flatten_gradient!(out, x::AbstractArray) = append!(out, vec(x))
_flatten_gradient!(out, x::Union{NamedTuple,Tuple}) = foreach(v -> _flatten_gradient!(out, v), x)
_flatten_gradient!(out, ::Any) = nothing

function vector_angle(a, b)
    return acosd(clamp(dot(a, b) / (norm(a) * norm(b)), -1, 1))
end

function gradient_angle(grad1, grad2)
    return vector_angle(flatten_gradient(grad1), flatten_gradient(grad2))
end

struct DataWrapper
    X_neg::Matrix{Float32}
    X_pos::Matrix{Float32}
    n_neg::Int
    n_pos::Int
    batch_neg::Int
    batch_pos::Int
    inds_neg::Vector{Int}
    inds_pos::Vector{Int}
end

function update_batch(data::DataWrapper)
    data.inds_neg .= sample(1:data.n_neg, data.batch_neg; replace=false)
    data.inds_pos .= sample(1:data.n_pos, data.batch_pos; replace=false)
end

function get_batch(data::DataWrapper)
    x = @views hcat(data.X_neg[:, data.inds_neg], data.X_pos[:, data.inds_pos])
    y = reshape(Float32.((1:(data.batch_neg+data.batch_pos)) .> data.batch_neg), 1, :)
    return x, y
end

function get_batch(data::DataWrapper, t_ind::Int)
    x = @views hcat(data.X_neg[:, t_ind], data.X_neg[:, data.inds_neg[2:end]], data.X_pos[:, data.inds_pos])
    y = reshape(Float32.((1:(data.batch_neg+data.batch_pos)) .> data.batch_neg), 1, :)
    return x, y
end

function _deeptoppush_gradient(model, ps, st, x, y)
    scores0 = forward_scores(model, ps, st, x, identity, nothing)
    neg_idx = findall(==(0.0f0), vec(y))
    t, Δt_s, hard_inds = topk_threshold_and_correction(neg_idx, scores0, 1)
    t_offset = Float32(t - sum(Δt_s .* scores0))

    ts = Lux.Training.TrainState(model, ps, st, Optimisers.Descent(0.0f0))
    loss = materialize(DeepTopPush())
    gs, loss_val, _, _ = Lux.Training.compute_gradients(
        Lux.Training.AutoEnzyme(), loss.loss_fn, (x, y, t_offset, Δt_s), ts,
    )
    return loss_val, gs, t, hard_inds[1]
end

function sampled_gradient(model, ps, st, data::DataWrapper)
    x, y = get_batch(data)
    loss_val, gs, t, hard_ind = _deeptoppush_gradient(model, ps, st, x, y)
    return (loss=loss_val, grads=gs, threshold=t, threshold_ind=data.inds_neg[hard_ind])
end

function enhanced_gradient(model, ps, st, data::DataWrapper, threshold_ind::Int=0)
    x, y = threshold_ind > 0 ? get_batch(data, threshold_ind) : get_batch(data)
    loss_val, gs, t, hard_ind = _deeptoppush_gradient(model, ps, st, x, y)
    return (loss=loss_val, grads=gs, threshold=t, threshold_ind=data.inds_neg[hard_ind])
end

function actual_gradient(model, ps, st, data::DataWrapper)
    scores_all_neg = forward_scores(model, ps, st, data.X_neg, identity, nothing)
    t_ind_true = argmax(scores_all_neg)
    x, y = get_batch(data, t_ind_true)
    loss_val, gs, t, hard_ind = _deeptoppush_gradient(model, ps, st, x, y)
    return (loss=loss_val, grads=gs, threshold=t, threshold_ind=data.inds_neg[hard_ind])
end
