using BSON
using Interpolations
using DataFrames
using EvalMetrics
using Statistics

function interpolate_roc_curve(curves, xq = logrange(1e-6, 1, length=1000))
    test_tpr = mean(curves) do c
        LinearInterpolation(Interpolations.deduplicate_knots!(c.test.fpr), c.test.tpr, extrapolation_bc=Flat())(xq)
    end
    train_tpr = mean(curves) do c
        LinearInterpolation(Interpolations.deduplicate_knots!(c.train.fpr), c.train.tpr, extrapolation_bc=Flat())(xq)
    end
    valid_tpr = mean(curves) do c
        LinearInterpolation(Interpolations.deduplicate_knots!(c.valid.fpr), c.valid.tpr, extrapolation_bc=Flat())(xq)
    end
    return((fpr = vec(Float64.(xq)), train_tpr, valid_tpr, test_tpr))
end

function convex_hull(fpr, tpr)
    points = sort(collect(zip(fpr, tpr)))
    valid_points = falses(length(points))
    fp, tp = -1.0, -1.0
    last_valid = 1
    for (i,p) in enumerate(points)
        if fp == p[1] && tp < p[2]  # we are at the same tpr
            valid_points[last_valid] = false 
            valid_points[i] = true
            last_valid = i
            fp, tp = points[last_valid]
        elseif tp < p[2]
            valid_points[i] = true
            last_valid = i
            fp, tp = points[last_valid]
        end
    end 
    points = points[valid_points]
    return((;fpr = first.(points), tpr = last.(points)))
end


function load_curves_from_file(filename; leave_zero = false)
    b = BSON.load(filename)
    (;test = convex_hull(roccurve(vec(b[:test][:y]), vec(b[:test][:s]))...),
      train = convex_hull(roccurve(vec(b[:train][:y]), vec(b[:train][:s]))...),
      valid = convex_hull(roccurve(vec(b[:valid][:y]), vec(b[:valid][:s]))...),
     )
end

function show_stats(curve)
    ks = (:train,:valid, :test)
    val = map((:train,:valid, :test)) do split
        LinearInterpolation(Interpolations.deduplicate_knots!(curve[split].fpr), curve[split].tpr, extrapolation_bc=Flat())([1e-5,1e-4,1e-3])
    end
    return((;zip(ks, val)...))
end

"""
    best_tpr_at_fpr(filenames::Vector{<:AbstractString}, fpr; split = :valid)

    select the curve according to the true positive rate on validation set at false positive rate `fpr`
"""
function best_tpr_at_fpr(filenames::Vector{<:AbstractString}, fpr; split = :train)
    curves = [load_curves_from_file(f; leave_zero = true) for f in filenames]
    best_curve = argmax(enumerate(curves)) do (i,curve)
        # println(filenames[i])
        # println(show_stats(curve))
        LinearInterpolation(Interpolations.deduplicate_knots!(curve[split].fpr), curve[split].tpr, extrapolation_bc=Flat())(fpr)
    end
    return(best_curve[2])
end

function load_curves_jmipod(loss_name, fpr; idir = "/mnt/personal/machava2/experiments/steganography_new/JMiPODSmall(0.1, 1.0, 0.375, 0.125)")
    dirfun(i) = joinpath(idir, "TrainConfig($(i), 120, 64, 64)", "OptDescent(0.01, 5, 0.8)","SRNet(true, 3, 1)", loss_name,"checkpoints")
    load_curves(dirfun, fpr)
end

CURVE_CACHE =  Dict()

function load_curves(dirfun, fpr)
    @show dirfun(0)
    get!(CURVE_CACHE, dirfun(0)*string(fpr)) do 
        curves = map(1:2) do i
            idir = dirfun(i)
            if !isdir(idir) return(missing) end
            best_tpr_at_fpr(readdir(idir; join = true), fpr)
        end
        return(interpolate_roc_curve(collect(skipmissing(curves))))
    end
end

function parse_τ(s)
    contains(s, "DeepTopPush") && return(1e-5)
    if !isnothing(findfirst(',',s))
        τ = parse(Float64,  s[findfirst('(',s)+1:findfirst(',',s)-1])
    else
        τ = parse(Float64,  s[findfirst('(',s)+1:findfirst(')',s)-1])
    end
    return(τ)
end

idir = "/home/pevnytom/julia/Pkg/ClassificationAtTopExperiments.jl/data/steganography_new/JMiPODSmall(0.1, 1.0, 0.375, 0.125)"
all_results = readdir(joinpath(idir, "TrainConfig(1, 120, 64, 64)", "OptDescent(0.01, 5, 0.8)","SRNet(true, 3, 1)"))

map(all_results) do loss_name
    try
        τ = parse_τ(loss_name)
        roc_curve = load_curves_jmipod(loss_name, τ; idir)
        stats = LinearInterpolation(logrange(1e-6, 1, length=1000), roc_curve.train_tpr, extrapolation_bc=Flat())([1e-5,1e-4,1e-3])
        (;loss_name,
         auc = auc_trapezoidal(logrange(1e-6, 1, length = 1000), roc_curve.train_tpr),
         tpr_at_001 = round(stats[3], digits = 3),
         tpr_at_0001 = round(stats[2], digits = 3),
         tpr_at_00001 = round(stats[1], digits = 3),
        )
    catch
        return(missing)
    end
end |> skipmissing |> DataFrame


configurations = [
 ("AdaptiveDelayedPatMatNP(1.0e-5, [20, 40, 60, 80, 100], [0.5, 0.1, 0.01, 0.001, 0.0001], 0.0, 1000.0)", 1e-3),
 ("AdaptiveDelayedPatMatNP(1.0e-5, [20, 40, 60, 80, 100], [0.5, 0.1, 0.01, 0.001, 0.0001], 0.0, 1000.0)", 1e-3),
 ("AdaptiveDelayedPatMatNP(1.0e-5, [20, 40, 60, 80, 100], [0.5, 0.1, 0.01, 0.001, 0.0001], 0.0, 1000.0)", 1e-3),
 ("DeepTopPush(0.0, Softplus)", 1e-5),
 ("MODE(0.001)", 1e-3),
 ("MODE(0.0001)", 1e-4),
 ("MODE(1.0e-5)", 1.0e-5),]

map(configurations) do (loss_name, τ)
    try
        roc_curve = load_curves_jmipod(loss_name, τ; idir)
        stats = LinearInterpolation(logrange(1e-6, 1, length=1000), roc_curve.train_tpr, extrapolation_bc=Flat())([1e-5,1e-4,1e-3])
        (;loss_name,
         auc = auc_trapezoidal(logrange(1e-6, 1, length = 1000), roc_curve.train_tpr),
         tpr_at_001 = round(stats[3], digits = 3),
         tpr_at_0001 = round(stats[2], digits = 3),
         tpr_at_00001 = round(stats[1], digits = 3),
        )
    catch
        return(missing)
    end
end |> skipmissing |> DataFrame



serialize("../srnet_cache.jls", CURVE_CACHE)