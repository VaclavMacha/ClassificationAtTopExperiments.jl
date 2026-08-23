using Experiments

function generate_configs(datasets,models,objectives,optimisers,trains;limit::Int=500)
    i = 0
    j = 1
    for train in trains, optimiser in optimisers
        for dataset in datasets, model in models, objective in objectives
            i += 1
            path = joinpath("confs", "config_$(i).toml")
            write_config(path, dataset, model, objective, optimiser, train)

            if i == limit
                i = 0
                j += 1
            end
        end
    end
end


#-------------------------------------------------------------------------------------------
# Formulations
#-------------------------------------------------------------------------------------------
SAVE_DIR = "steganography_new"


#-------------------------------------------------------------------------------------------
# JMiPODSmall
#-------------------------------------------------------------------------------------------

objectives = (
    # AdaptiveDelayedPatMatNP(λ=0, epochs = [20], τs = [1e-3], τ=1e-4),
    AdaptiveDelayedPatMatNP(λ=0, epochs = [20, 40, 60], τs = [1e-2, 1e-3, 1e-4], τ=1e-5),
    AdaptiveDelayedPatMatNP(λ=0, epochs = [20, 40, 60, 80, 100], τs = [0.5, 1e-1, 1e-2, 1e-3, 1e-4], τ=1e-5),
    AdaptiveDelayedPatMatNP(λ=0, epochs = [20, 40, 60, 80, 100], τs = [0.5, 1e-1, 1e-2, 1e-3, 1e-4], τ=1e-5, λ_max = 100),
    AdaptiveDelayedPatMatNP(λ=0, epochs = [20, 40, 60, 80, 100], τs = [0.5, 1e-1, 1e-2, 1e-3, 1e-4], τ=1e-5, λ_max = 1000),
)


# optimisers
optimisers = (
    OptDescent(eta=1e-2, decay_every=5),
)

# SGD
datasets = (
    JMiPODSmall(payload=0.1, ratio=1),
)

trains = (
    TrainConfig(;
        seed=seed,
        epoch_max=epoch_max,
        checkpoint_every=5,
        eval_all=true,
        batch_neg=batch_size,
        batch_pos=batch_size,
        device="GPU",
        save_dir=SAVE_DIR,
        force=false,
    )
    for seed in 1:2
    for batch_size in [64]
    for epoch_max in [120]
)

generate_configs(datasets, (SRNet(true,3,1),), objectives, optimisers, trains)
