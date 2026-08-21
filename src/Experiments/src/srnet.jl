# SRNet — Deep Residual Network for Steganalysis (Boroumand et al., 2019)
#
# Lux port of the original Flux implementation. The two custom residual blocks (Type2/Type3)
# are `@concrete struct <: Lux.AbstractLuxContainerLayer` rather than `Lux.@compact` — verified
# (lux_prototype/srnet_verify.jl, this session) to match the original Flux model exactly
# (forward pass bit-identical on CPU, ~1e-6 on Reactant; gradients match to ~1e-6) — and,
# critically, `@compact` was found to hang/segfault Reactant's GPU backward-pass compile for
# this network's depth, while this container-layer form compiles and runs correctly. Field
# order in each container matches the original Flux struct field order exactly (`type1,
# convbn` / `shortcut_conv, shortcut_bn, type1, convbn, pool`) — this is relied on by
# `load_srnet_weights!` below, which walks `ps`/`st` structurally in that same order.

srnet_convbn(in_ch, out_ch) = Lux.Chain(
    Lux.Conv((3, 3), in_ch => out_ch; use_bias=false, pad=1),
    Lux.BatchNorm(out_ch),
)

srnet_type1(in_ch, out_ch) = Lux.Chain(srnet_convbn(in_ch, out_ch), relu)

@concrete struct SRNetType2 <: Lux.AbstractLuxContainerLayer{(:type1, :convbn)}
    type1
    convbn
end

function (b::SRNetType2)(x, ps, st)
    y1, st1 = b.type1(x, ps.type1, st.type1)
    y2, st2 = b.convbn(y1, ps.convbn, st.convbn)
    return y2 .+ x, (; type1=st1, convbn=st2)
end

@concrete struct SRNetType3 <: Lux.AbstractLuxContainerLayer{(:shortcut_conv, :shortcut_bn, :type1, :convbn, :pool)}
    shortcut_conv
    shortcut_bn
    type1
    convbn
    pool
end

function (b::SRNetType3)(x, ps, st)
    s, st_sc = b.shortcut_conv(x, ps.shortcut_conv, st.shortcut_conv)
    shortcut, st_sbn = b.shortcut_bn(s, ps.shortcut_bn, st.shortcut_bn)
    y1, st1 = b.type1(x, ps.type1, st.type1)
    y2, st2 = b.convbn(y1, ps.convbn, st.convbn)
    main, st_pool = b.pool(y2, ps.pool, st.pool)
    st_new = (; shortcut_conv=st_sc, shortcut_bn=st_sbn, type1=st1, convbn=st2, pool=st_pool)
    return shortcut .+ main, st_new
end

srnet_type2(ch) = SRNetType2(srnet_type1(ch, ch), srnet_convbn(ch, ch))

function srnet_type3(in_ch, out_ch)
    return SRNetType3(
        Lux.Conv((1, 1), in_ch => out_ch; use_bias=false, stride=2),
        Lux.BatchNorm(out_ch),
        srnet_type1(in_ch, out_ch),
        srnet_convbn(out_ch, out_ch),
        Lux.MeanPool((3, 3); stride=2, pad=1),
    )
end

function build_srnet(; in_channels=1, n_out=1)
    return Lux.Chain(
        srnet_type1(in_channels, 64),
        srnet_type1(64, 16),
        srnet_type2(16),
        srnet_type2(16),
        srnet_type2(16),
        srnet_type2(16),
        srnet_type2(16),
        srnet_type3(16, 16),
        srnet_type3(16, 64),
        srnet_type3(64, 128),
        srnet_type3(128, 256),
        srnet_type1(256, 512),
        srnet_convbn(512, 512),
        Lux.GlobalMeanPool(),
        Lux.FlattenLayer(),
        Lux.Dense(512 => n_out),
    )
end

# ------------------------------------------------------------------------------------------
# Load weights from an HDF5 file produced by scripts_python/prepare_srnet_weights.py.
#
# UNTESTED against real weights in this session (no GPU/pretrained-checkpoint access) — please
# re-run `scripts/test_srnet.jl`'s parity check (build Julia SRNet, load these weights, compare
# against the PyTorch reference output within 1f-4) before trusting this in an experiment.
#
# Purely structural: walks the `ps`/`st` NamedTuple trees directly (no dependency on the Lux
# layer objects at all) rather than dispatching on layer type, since every container in this
# model — `Lux.Chain` and the two custom `SRNetType2`/`SRNetType3` structs above — already
# stores its parameters/states as a NamedTuple keyed in the exact same order as the original
# Flux struct's field order (by construction, see the comment at the top of this file). This
# reproduces the depth-first order `Flux.params(model)` used on the original Flux definition,
# in a single pass that also picks up BatchNorm running stats at the point each BatchNorm leaf
# is visited (the original code did this as a second pass over `Flux.modules(model)` — same
# depth-first order, just now folded into one traversal).
# ------------------------------------------------------------------------------------------
function _hdf5_weight(w, target_size::Tuple)
    # HDF5.jl reverses numpy dim order on read; undo that per tensor type.
    if ndims(w) == 4 && size(w) != target_size
        w = permutedims(w, (3, 4, 2, 1))  # (out,in,H,W) → (H,W,in,out)
        # PyTorch does cross-correlation, Lux.Conv (like Flux.Conv) flips kernels —
        # rotate spatial dims 180° to compensate.
        w = w[end:-1:1, end:-1:1, :, :]
    elseif ndims(w) == 2 && size(w) != target_size
        w = permutedims(w, (2, 1))  # (in,out) → (out,in)
    end
    size(w) == target_size || error("Shape mismatch: model=$(target_size), file=$(size(w))")
    return w
end

function _load_weights!(ps::NamedTuple, st::NamedTuple, next_weight!, next_bn!)
    if haskey(ps, :scale) && haskey(ps, :bias) && haskey(st, :running_mean)
        # BatchNorm leaf: scale=γ, bias=β (trainable), running_mean/running_var (buffers).
        copyto!(ps.scale, _hdf5_weight(next_weight!(), size(ps.scale)))
        copyto!(ps.bias, _hdf5_weight(next_weight!(), size(ps.bias)))
        μ, σ² = next_bn!()
        copyto!(st.running_mean, μ)
        copyto!(st.running_var, σ²)
    elseif haskey(ps, :weight)
        # Conv or Dense leaf.
        copyto!(ps.weight, _hdf5_weight(next_weight!(), size(ps.weight)))
        if haskey(ps, :bias)
            copyto!(ps.bias, _hdf5_weight(next_weight!(), size(ps.bias)))
        end
    else
        # Container (Chain, SRNetType2/3) or parameterless leaf (MaxPool/relu/FlattenLayer,
        # which have empty ps/st NamedTuples and so no-op here) — recurse in field order.
        for k in propertynames(ps)
            _load_weights!(getproperty(ps, k), getproperty(st, k), next_weight!, next_bn!)
        end
    end
    return nothing
end

function load_srnet_weights!(ps, st, path::AbstractString)
    HDF5.h5open(path, "r") do f
        ks = sort(filter(k -> all(isdigit, k), keys(f)))
        i = Ref(0)
        next_weight! = function ()
            i[] += 1
            i[] <= length(ks) || error("Ran out of weight tensors in $path")
            return read(f, ks[i[]])
        end

        if haskey(f, "running_mean")
            mks = sort(keys(f["running_mean"]))
            j = Ref(0)
            next_bn! = function ()
                j[] += 1
                j[] <= length(mks) || error("Ran out of BatchNorm stats in $path")
                k = mks[j[]]
                return read(f, "running_mean/$k"), read(f, "running_var/$k")
            end
        else
            @warn "No BatchNorm running statistics in $path — test-mode inference " *
                  "will use freshly-initialized stats. Re-export with prepare_srnet_weights.py."
            next_bn! = () -> error("no BatchNorm stats available")
        end

        _load_weights!(ps, st, next_weight!, next_bn!)
    end
    return ps, st
end
