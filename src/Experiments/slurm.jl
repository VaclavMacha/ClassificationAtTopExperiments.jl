#!/usr/bin/env sh
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH -p amdgpu
#=

srun --unbuffer -D /home/pevnytom/julia/Pkg/ClassificationAtTopExperiments.jl/src/Experiments  /home/pevnytom/.julia/juliaup/julia-1.12.7+0.x64.linux.gnu/bin/julia --project=. --color=no --startup-file=no --threads=auto "${BASH_SOURCE[0]}" "$@"
exit
=#

# parse args
id = parse(Int, ENV["SLURM_ARRAY_TASK_ID"])
path = joinpath("confs", "config_$(id).toml")

# precompilation
s = rand(1:60)
@info """
Configuration:
⋅ File: $(basename(path))
⋅ Dir: $(dirname(path))
⋅ Sleep: $(s)s
"""
sleep(s)


using CUDA
using cuDNN
using Experiments
using Random

Experiments.datasetsdir(args...) = joinpath("/mnt/personal/machava2", "datasets", args...)
# path = "/mnt/personal/machava2/experiments/steganography_new/JMiPODSmall(0.1, 1.0, 0.375, 0.125)/TrainConfig(1, 90, 64, 64)/OptDescent(0.01, 5, 0.8)/SRNet(true, 3, 1)/AdaptiveDelayedPatMatNP(0.0001, [20], [0.001], 0.0)/config.toml"

load_or_run(load_config(path)...)
