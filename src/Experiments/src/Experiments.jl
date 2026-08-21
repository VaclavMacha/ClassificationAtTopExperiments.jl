module Experiments

using BSON
using CSV
using ChainRulesCore
using ConcreteStructs
using DataFrames
using Dates
using Distributions
using Enzyme
using FiniteDifferences
using HDF5
using ImageCore
using JpegTurbo
using JSON3
using LinearAlgebra
using Logging
using LoggingExtras
using Lux
using MLDataDevices
using MLUtils
using Optimisers
using ProgressMeter: durationstring, speedstring, @showprogress
using Random
using Reactant
using Roots
using Statistics
using StatsBase
using TimerOutputs
using TOML

import Boltz
import CUDA  # not used directly — importing it works around a Reactant GPU-backend
             # library-loading bug (missing cuBLASLt symbols) documented in
             # https://github.com/EnzymeAD/Reactant.jl/issues/2370; loading CUDA.jl first
             # pulls in a dependency Reactant's own bundled CUDA runtime needs but doesn't
             # trigger loading itself.
import cuDNN  # not used directly either — Reactant_jll bundles its own cuDNN build for the
              # XLA/cudnn_frontend GPU backend, and on at least one cluster that bundled build
              # (cuDNN 9.21.0, confirmed via `LD_DEBUG=libs`) is missing
              # `libcudnn_engines_tensor_ir.so`, crashing the whole process (uncaught
              # `cudnn_frontend::cudnnException`, `CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED`) the
              # first time a GPU conv needs that engine — happened with SRNet, not with
              # simpler models, so it's shape/engine-heuristic dependent, not universal.
              # Importing cuDNN.jl here loads CUDA.jl's own (complete) cuDNN artifact into the
              # process *before* Reactant/XLA ever touches the GPU; cuDNN's shared libraries are
              # dlopen'd by soname, so whichever `libcudnn.so.9` loads first "wins" and later
              # engine lookups resolve against its (complete) sibling plugin files instead of
              # Reactant_jll's own incomplete bundled ones.
import MLDatasets

using Base: @kwdef

# exports
export Nsf5, Nsf5Small
export JMiPOD, JMiPODSmall, JMiPODDebug
export MNIST, FashionMNIST
export CIFAR10, CIFAR20, CIFAR100
export SVHN2, SVHN2Extra
export Ember

export CrossEntropy, ECM
export PatMat, PatMatNP, DelayedPatMatNP, AdaptiveDelayedPatMatNP
export TopPush, TopPushK, TopMeanK, TauFPL
export Grill, GrillNP
export DeepTopPush, DeepTopPushCross
export MODE

export Linear
export EfficientNetB0
export SimpleConv
export SRNet

export OptDescent, OptADAM, OptRMSProp

export TrainConfig

export load_or_run, is_solved
export load_config, write_config
export load_checkpoint, save_checkpoint


# Defaults paths
const TO = TimerOutput()
const PROJECT_DIR = get(ENV, "PROJECT_DIR", abspath(joinpath(@__DIR__, "../../../")))

datadir(args...) = joinpath(PROJECT_DIR, "data", args...)
datasetsdir(args...) = joinpath(PROJECT_DIR, "data", "datasets", args...)
pretraineddir(args...) = joinpath(PROJECT_DIR, "data", "pretrained", args...)


function copy_solution(path)
    dir = dirname(path)
    if !isdir(dir) || !isdir(joinpath(dir, "checkpoints"))
        return
    end

    files = filter(isfile, readdir(joinpath(dir, "checkpoints"), join=true))
    if isempty(files)
        return
    end
    epochs = parse.(Int, filter.(isdigit, basename.(files)))
    i = argmax(epochs)
    cp(files[i], path)
end



function solution_path(dir::AbstractString, epoch::Int=-1)
    if epoch < 0
        path = joinpath(dir, "solution.bson")

        if !isfile(path)
            copy_solution(path)
        end
    else
        path = joinpath(dir, "checkpoints", "checkpoint_epoch=$(epoch).bson")
    end
    return path
end

config_path(dir::AbstractString) = joinpath(dir, "config.toml")
timer_path(dir::AbstractString) = joinpath(dir, "timer.json")
explog_path(dir::AbstractString) = joinpath(dir, "experiment.log")
errlog_path(dir::AbstractString) = joinpath(dir, "error.log")

# Saving and loading of checkpoints
load_checkpoint(path) = BSON.load(path, @__MODULE__)
save_checkpoint(path, model) = BSON.bson(path, model)

# TrainConfig
@kwdef struct TrainConfig
    seed::Int = 1234
    epoch_max::Int = 100
    checkpoint_every::Int = 10
    batch_pos::Int = 0
    batch_neg::Int = 0
    force::Bool = false
    device::String = "CPU"
    save_dir::String = "results"
    eval_all::Bool = true
end

parse_type(::Val{:TrainConfig}) = TrainConfig
function _exclude(::Type{TrainConfig})
    return (:checkpoint_every, :device, :force, :save_dir, :eval_all)
end

# includes
include("loaders.jl")
include("datasets.jl")
include("losses.jl")
include("srnet.jl")
include("models.jl")
include("optimisers.jl")
include("logging.jl")
include("configs.jl")
include("train.jl")
include("convergence.jl")

function __init__()
    get!(ENV, "DATADEPS_LOAD_PATH", "/mnt/personal/machava2/datasets")
end

end # module
