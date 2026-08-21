function experiment_dir(
    dataset::DatasetType,
    model_type::ModelType,
    loss_type::LossType,
    opt_type::OptimiserType,
    train_config::TrainConfig;
)
    return datadir(
        train_config.save_dir,
        _string(dataset),
        _string(train_config),
        _string(opt_type),
        _string(model_type),
        _string(loss_type),
    )
end

function is_solved(path::AbstractString, force::Bool=false)
    args = load_config(path; update=false)
    dir = experiment_dir(args...)
    return isfile(solution_path(dir)) && !force
end

load_or_run(path) = load_or_run(load_config(path)...)

# ------------------------------------------------------------------------------------------
# Device selection. "CPU" is plain `Array`s + Enzyme AD, no Reactant tracing — the closest
# analogue to the old Flux/CPU path, and useful for quick local iteration without paying
# Reactant's compile latency. "GPU" moves everything through `Lux.reactant_device()`, which
# auto-selects whatever backend `Reactant.set_default_backend` last succeeded at selecting.
# `Lux.Training.compute_gradients`/`single_train_step!` auto-compile via Reactant whenever
# their inputs are Reactant device arrays, and fall back to plain Enzyme otherwise — so the
# rest of this file doesn't need to branch on which device is in use.
# ------------------------------------------------------------------------------------------
function select_device(name::AbstractString)
    name == "CPU" && return identity
    name == "GPU" || error("device must be \"CPU\" or \"GPU\", got $(repr(name))")
    try
        Reactant.set_default_backend("gpu")
    catch e
        @warn "Reactant.set_default_backend(\"gpu\") failed — falling back to CPU" exception = e
        Reactant.set_default_backend("cpu")
    end
    return Lux.reactant_device()
end

to_host(x::AbstractArray) = Array(x)
to_host(x::Union{NamedTuple,Tuple}) = map(to_host, x)
to_host(x) = x

function load_or_run(
    dataset::DatasetType,
    model_type::ModelType,
    loss_type::LossType,
    opt_type::OptimiserType,
    train_config::TrainConfig;
)
    seed = train_config.seed
    force = train_config.force
    epoch_max = train_config.epoch_max
    checkpoint_every = train_config.checkpoint_every
    batch_pos = train_config.batch_pos
    batch_neg = train_config.batch_neg
    eval_all = train_config.eval_all
    dev = select_device(train_config.device)

    dir = experiment_dir(dataset, model_type, loss_type, opt_type, train_config)
    solution = nothing

    # if isfile(solution_path(dir)) && !force
    #     @info "Loading existing solution"
    #     return load_checkpoint(solution_path(dir))
    # end
    write_config(config_path(dir), dataset, model_type, loss_type, opt_type, train_config)
    reset_timer!(TO)

    logger = generate_logger(dir)
    with_logger(logger) do
        @info """
        Initialization:
        ⋅ Dir: $(dir)
        ⋅ Dataset: $(_string(dataset))
        ⋅ Model: $(_string(model_type))
        ⋅ Loss: $(_string(loss_type))
        ⋅ Optimiser: $(_string(opt_type))
        """

        rng = Random.default_rng()
        local train, valid, test, model, ps, st, loss
        @timeit TO "Initialization" begin
            Random.seed!(rng, seed)
            Random.seed!(seed)
            @timeit TO "Data Loading" begin
                train, valid, test = load(dataset)
            end
            arch = materialize(dataset, model_type)
            ps0, st0 = setup_params(rng, arch, model_type)
            model, ps, st = arch, (ps0 |> dev), (st0 |> dev)
            loss = if isa(loss_type, MODE)
                materialize(loss_type, sum(train.targets .== 0))
            else
                materialize(loss_type)
            end
        end

        # Batch loader
        batch_size = batch_neg + batch_pos
        if batch_size == 0
            loader = (getobs(train),)
        else
            buffer = if isa(loss_type, AbstractDeepTopPush) || isa(loss_type, MODE)
                buffer_inds
            else
                () -> Int[]
            end
            loader = BatchLoader(train; buffer, batch_neg, batch_pos)
            buffer_init!(vec(train.targets); epoch=0)
        end
        iter_max = length(loader)

        opt = materialize(opt_type, iter_max)
        train_state = Lux.Training.TrainState(model, ps, st, opt)

        p = Progress(; epoch_max, iter_max)

        state = Dict{Symbol,Any}(
            :dev => dev,
            :epoch => 0,
            :dir => dir,
            :train_loader => EvalLoader(train, 512),
            :valid_loader => EvalLoader(valid, 512),
            :test_loader => EvalLoader(test, 512),
            :compiled_cache => Dict{Tuple,Any}(),
        )
        # solution = checkpoint!(state, model, loss, train_state; eval_all)

        optionals = () -> tuple()

        flag = false
        training_stats = Dict(
            :loss_batch => Float32[],
            :loss_grad => Float32[],
            :threshold_id => Int[],
        )
        start!(p, optionals()...)
        for epoch in 1:epoch_max
            state[:epoch] += 1
            @timeit TO "Epoch" begin
                for (iter, batch) in enumerate(loader)
                    @timeit TO "Loading batch" begin
                        x, y = batch
                        y = Matrix{Bool}(y)
                        x_dev, y_dev = (x, y) .|> dev
                    end

                    inds = isa(loader, BatchLoader) ? loader.last_batch : collect(1:numobs(train))

                    @timeit TO "Gradient step" begin
                        extra = loss.prepare(model, train_state.parameters, train_state.states, x_dev, y_dev, inds, epoch, dev, state[:compiled_cache])
                        extra_dev = extra .|> dev
                        data = (x_dev, y_dev, extra_dev...)
                        gs, training_loss, _, train_state = Lux.Training.single_train_step!(
                            Lux.Training.AutoEnzyme(), loss.loss_fn, data, train_state,
                        )
                        progress!(p, iter, epoch, optionals()...)
                    end

                    push!(training_stats[:loss_batch], Float32(training_loss))
                    # compiled_regularized = get!(() -> (@compile regularizer(gs)), state[:compiled_cache], tuple(:regularizer))
                    # push!(training_stats[:loss_grad], sqrt(Float32(compiled_regularized(gs))))
                    # push!(training_stats[:loss_grad], sqrt(regularizer(gs)))
                    if isa(loader, BatchLoader)
                        _inds_delayed = _find_delayed_inds(loader)
                        if !isnothing(_inds_delayed)
                            append!(training_stats[:threshold_id], _inds_delayed)
                        end
                    end

                    if mod(iter, 200) == 0
                        @timeit TO "Garbage Collector" begin
                            GC.gc(true);GC.gc(true);GC.gc(true)
                        end
                    end

                    flag = isnan(training_loss) || isinf(training_loss)
                    if flag
                        println("breaking due to flag: ",training_loss)
                        break
                    end
                end
            end

            if mod(epoch, checkpoint_every) == 0 || epoch == epoch_max || flag
                evl = epoch == epoch_max ? true : eval_all
                solution = checkpoint!(state, model, loss, train_state; eval_all=evl, training_stats=training_stats)
            end
            @timeit TO "Garbage Collector" begin
                GC.gc(true)
            end
            flag && break
        end
        finish!(p, optionals()...)
        save_checkpoint(solution_path(dir), solution)
    end
    return solution
end

# Diagnostic-only loss value (for the loss_train/loss_valid/loss_test progress logs) — NOT
# part of the gradient computation. Iterates the loader batch-by-batch calling `prepare`/
# `loss_fn` directly (no `compute_gradients`), always with `inds = Int[]` — for
# DelayedPatMatNP-family losses this leaves the persistent training buffer untouched
# (`buffer_update!` is a no-op on empty `inds`).
#
# NOTE on what that buffer actually contains here: this is NOT always the "treat this
# evaluation batch as a self-contained population" cold-start case. `buffer_extract()` returns
# whatever the persistent `DELAYED_LABELS`/`DELAYED_SCORES` buffer currently holds — empty only
# on the very first checkpoint (before any real training minibatch has run `prepare` with
# nonempty `inds`); after that, it holds the cumulative TRAIN-set scores from actual training
# steps (checkpoint calls never write to it, regardless of which loader — train/valid/test —
# is being evaluated). So for DelayedPatMatNP/AdaptiveDelayedPatMatNP, `loss_valid`/`loss_test`
# use a threshold/λ estimated from the TRAIN buffer's current state, applied to the valid/test
# batch's own labels/scores — a reasonable diagnostic (train-derived operating point evaluated
# on each split), but not literally "the DelayedPatMat loss as if this split were its own full
# population." Worth keeping in mind when interpreting `loss_valid`/`loss_test` for this family.
function checkpoint_loss(loss, model, ps, st, loader::EvalLoader, dev, epoch, cache)
    total = 0.0
    n = 0
    for (inds, (x, y)) in loader
        y = Matrix{Bool}(y)
        x_dev, y_dev = (x, y) .|> dev
        extra = loss.prepare(model, ps, st, x_dev, y_dev, Int[], epoch, dev, cache)
        extra_dev = extra .|> dev
        data = (x_dev, y_dev, extra_dev...)
        loss_val = compiled_loss_value(loss.loss_fn, model, data, ps, st, dev, cache)
        total += Float64(loss_val) * length(inds)
        n += length(inds)
    end
    return Float32(total / max(n, 1))
end

function checkpoint!(state, model, loss, train_state; eval_all::Bool=true, kwargs...)
    ps, st = LuxCore.testmode(train_state.parameters), LuxCore.testmode(train_state.states)
    solution = Dict{Symbol,Any}(
        # :model => model,
        # :ps => deepcopy(to_host(ps)),
        # :st => deepcopy(to_host(st)),
        :epoch => state[:epoch],
        kwargs...,
    )
    epoch = state[:epoch]

    if eval_all
        @timeit TO "Evaluation" begin
            dev = state[:dev]
            train = state[:train_loader]
            valid = state[:valid_loader]
            test = state[:test_loader]
            cache = state[:compiled_cache]
            @timeit TO "Train scores" y_train, s_train = eval_model(train, model, ps, st, dev, cache)
            @timeit TO "Valid scores" y_valid, s_valid = eval_model(valid, model, ps, st, dev, cache)
            @timeit TO "Test scores" y_test, s_test = eval_model(test, model, ps, st, dev, cache)

            solution[:train] = Dict(:y => y_train, :s => s_train)
            solution[:valid] = Dict(:y => y_valid, :s => s_valid)
            solution[:test] = Dict(:y => y_test, :s => s_test)
            # solution[:loss_train] = loss_train
            # solution[:loss_valid] = loss_valid
            # solution[:loss_test] = loss_test
        end
    end
    @timeit TO "Saving" begin
        path = solution_path(state[:dir], state[:epoch])
        mkpath(dirname(path))
        save_checkpoint(path, solution)
    end
    return solution
end

# Reactant requires a fixed input shape per compiled function — `cache` (a `Dict{Tuple,Any}`
# scoped to this `load_or_run` call, so it persists across every checkpoint of the run, not
# just within one `eval_model` call) memoizes one compiled forward pass per distinct batch
# shape seen, since `EvalLoader` batches share `d.batch_size` except for a possibly-shorter
# final batch. Under `dev === identity` (CPU/Enzyme), no compilation is needed at all — a
# plain eager forward pass is used directly.
function compiled_forward(model, x, ps, st, dev, cache)
    dev === identity && return first(Lux.apply(model, x, ps, Lux.testmode(st)))
    key = size(x)
    f = get!(cache, key) do
        Reactant.@compile Lux.apply(model, x, ps, Lux.testmode(st))
    end
    return first(f(model, x, ps, Lux.testmode(st)))
end

# Diagnostic-only compiled loss evaluation, used by `checkpoint_loss` — mirrors
# `compiled_forward`, but compiles the WHOLE `loss_fn(model, ps, st, data)` call rather than
# just the plain forward pass, since we need a loss VALUE here, not gradients. Calling `loss_fn`
# eagerly on GPU (as `checkpoint_loss` originally did) crashes: `loss_fn`'s own internal
# `Lux.apply(model, x, ps, st)` call is only ever compiled as part of `Lux.Training.
# compute_gradients`/`single_train_step!`'s automatic Reactant tracing during actual training —
# called directly and eagerly, it hits the same scalar-indexing-on-`ConcretePJRTArray` crash
# `forward_scores` had before being routed through `compiled_forward`. `loss_fn` is documented
# (top of losses.jl) as "the plain, Reactant/Enzyme-compilable objective," so it's safe to
# `@compile` standalone — it's the exact function Reactant already traces inside
# `single_train_step!`, just without differentiating it. Cache keys are prefixed with `:loss` to
# avoid colliding with `compiled_forward`'s plain-`size(x)` keys in the same shared `cache`.
function compiled_loss_value(loss_fn, model, data, ps, st, dev, cache)
    dev === identity && return first(loss_fn(model, ps, st, data))
    key = (:loss, map(size, data)...)
    f = get!(cache, key) do
        Reactant.@compile loss_fn(model, ps, st, data)
    end
    return first(f(model, ps, st, data))
end

function eval_model(loader::EvalLoader, model, ps, st, dev, cache)
    if length(loader) == 1
        data, = iterate(loader)
        inds, (x, y) = data
        x_dev, = (x,) .|> dev
        s = to_host(compiled_forward(model, x_dev, ps, st, dev, cache))
        return to_host(y), s
    else
        n = numobs(loader)
        s = zeros(Float32, 1, n)
        y = similar(loader.data.targets, 1, n)
        k = length(loader)
        K = ceil(Int, k / 10)

        @info "Evaluation:"
        for (i, data) in enumerate(loader)
            mod(i, K) == 0 && @info "Progress: $(i)/$(k)"
            inds, (xi, yi) = data
            xi_dev, = (xi,) .|> dev
            y[inds] .= yi[:]
            s[inds] .= vec(to_host(compiled_forward(model, xi_dev, ps, st, dev, cache)))
        end
        return y, s
    end
end
