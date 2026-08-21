abstract type ModelType end

# `setup_params(rng, model, model_type)` is the hook for pretrained-weight loading — default
# falls back to plain `Lux.setup`. Overloaded below for `SRNet` (custom HDF5 loader) and
# `EfficientNetB0` (Boltz's own pretrained mechanism, triggered through `Lux.setup` itself, but
# needing a fresh binary head afterwards since Boltz requires nclasses=1000 for pretrained=true).
setup_params(rng, model, ::ModelType) = Lux.setup(rng, model)

# ------------------------------------------------------------------------------------------
# linear models
# ------------------------------------------------------------------------------------------
struct Linear <: ModelType end

parse_type(::Val{:Linear}) = Linear

function materialize(::AbstractNsf5, ::Linear)
    return Lux.Dense(22510 => 1; use_bias=false)
end

function materialize(::AbstractJMiPOD, ::Linear)
    return Lux.Chain(Lux.FlattenLayer(), Lux.Dense(196608 => 1; use_bias=false))
end

function materialize(D::AbstractVision, ::Linear)
    return Lux.Chain(Lux.FlattenLayer(), Lux.Dense(prod(obs_size(D)) => 1; use_bias=false))
end

function materialize(::AbstractEmber, ::Linear)
    return Lux.Dense(2381 => 1; use_bias=false)
end


# ------------------------------------------------------------------------------------------
# EfficientNet — via Boltz.jl (replaces the old Flux-only EfficientNet.jl package).
#
# NOTE: GoogLeNet/MobileNetv3 have been dropped — neither Boltz.jl nor any other actively
# maintained Lux package currently provides them, and there is no reasonable path to port
# Metalhead's Flux implementations without depending on Flux itself.
# ------------------------------------------------------------------------------------------
abstract type AbstractEfficientNet <: ModelType end

@kwdef struct EfficientNetB0 <: AbstractEfficientNet
    pretrained::Bool = false
end

parse_type(::Val{:EfficientNetB0}) = EfficientNetB0

function materialize(::AbstractJMiPOD, m::EfficientNetB0)
    return Boltz.Vision.EfficientNet(:b0; pretrained=false, nclasses=1, in_channels=3)
end

function setup_params(rng, model::Boltz.Vision.EfficientNet, m::EfficientNetB0)
    m.pretrained || return Lux.setup(rng, model)

    # Boltz requires nclasses=1000 for pretrained=true (ImageNet head) — load that, then keep
    # everything except `top` (the classifier head), which stays freshly-initialized at the
    # binary (nclasses=1) width `model` was actually constructed with. Mirrors the original
    # EfficientNet.jl-based code's "pretrained backbone + fresh binary head" fine-tuning setup.
    pretrained_model = Boltz.Vision.EfficientNet(:b0; pretrained=true, nclasses=1000, in_channels=3)
    ps_pre, st_pre = Lux.setup(rng, pretrained_model)
    ps, st = Lux.setup(rng, model)
    ps = (; ps..., stem=ps_pre.stem, blocks=ps_pre.blocks, head=ps_pre.head)
    st = (; st..., stem=st_pre.stem, blocks=st_pre.blocks, head=st_pre.head)
    return ps, st
end

# ------------------------------------------------------------------------------------------
# SRNet
# ------------------------------------------------------------------------------------------
@kwdef struct SRNet <: ModelType
    pretrained::Bool = false
    in_channels::Int = 3
    n_out::Int = 1
end

parse_type(::Val{:SRNet}) = SRNet

function materialize(::AbstractJMiPOD, m::SRNet)
    return build_srnet(; in_channels=m.in_channels, n_out=m.n_out)
end

function setup_params(rng, model, m::SRNet)
    m.pretrained || return Lux.setup(rng, model)

    # The pretrained checkpoint has a 2-logit head (cover, stego); load into a matching n_out=2
    # model first, then, if the requested model only wants 1 output, algebraically collapse the
    # last Dense layer to s = logit(stego) - logit(cover) — the same decision function used
    # elsewhere in the binary framework — while every earlier layer's weights carry over as-is.
    net2 = build_srnet(; in_channels=m.in_channels, n_out=2)
    ps2, st2 = Lux.setup(rng, net2)
    load_srnet_weights!(ps2, st2, pretraineddir("srnet.h5"))

    m.n_out == 2 && return ps2, st2
    m.n_out == 1 || error("SRNet: pretrained head has 2 outputs; n_out must be 1 or 2")

    last_key = last(propertynames(ps2))
    fc = getproperty(ps2, last_key)
    head = (weight=fc.weight[2:2, :] .- fc.weight[1:1, :], bias=fc.bias[2:2] .- fc.bias[1:1])
    ps = merge(ps2, NamedTuple{(last_key,)}((head,)))
    return ps, st2
end

# ------------------------------------------------------------------------------------------
# Custom conv
# ------------------------------------------------------------------------------------------
struct SimpleConv <: ModelType end

parse_type(::Val{:SimpleConv}) = SimpleConv

function materialize(::AbstractVisionGray, ::SimpleConv)
    return Lux.Chain(
        Lux.Conv((5, 5), 1 => 20, relu; stride=(1, 1)),
        Lux.MaxPool((2, 2)),
        Lux.Conv((5, 5), 20 => 50, relu; stride=(1, 1)),
        Lux.MaxPool((2, 2)),
        Lux.FlattenLayer(),
        Lux.Dense(800 => 1),
    )
end

function materialize(::AbstractVisionColor, ::SimpleConv)
    return Lux.Chain(
        Lux.Conv((3, 3), 3 => 64, relu; pad=Lux.SamePad()),
        Lux.MaxPool((2, 2)),
        Lux.Conv((3, 3), 64 => 128, relu; pad=Lux.SamePad()),
        Lux.MaxPool((2, 2)),
        Lux.Conv((3, 3), 128 => 128, relu; pad=Lux.SamePad()),
        Lux.MaxPool((2, 2)),
        Lux.FlattenLayer(),
        Lux.Dense(2048 => 1),
    )
end
