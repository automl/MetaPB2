# Smoke test: log_tabpfn_pb2.py shrunk to 20k timesteps (batch 1k, perturbation every 5k). Same envs, wide search
# space, log-scaled lr, model and population of 8 (two exploits per round, so pending configs get hallucinated).
import json
from collections import OrderedDict

from ray import tune
from ray.air import FailureConfig

from src.rl.environment_families import FAMILIES, G_PLANET
from src.utils import get_float_transformer

num_seeds = 25
seed = OrderedDict({'seed': [i for i in range(num_seeds)]})

"""
Specifying the run environment
"""


hyperparameters = ["lr", "lambda", "clip_param"]

def get_trial_name(experiment_config):
    algorithm = experiment_config['tune_config']['scheduler']['type']
    env = experiment_config['param_space']["env"]
    env_config = experiment_config['param_space']["env_config"]
    if 'name' in env_config:
        env += f" {env_config['name']}"
    trial_name = {'task_name': env, 'algorithm': f'{algorithm}'}
    return json.dumps(trial_name)

"""
Specifying the parameter space
"""
param_space = OrderedDict({
    "seed": [tune.randint(0, 10_000)],
    "framework": ["torch"],
    "lr": [tune.loguniform(1e-6, 1e-2)],
    "lambda": [tune.uniform(0.9, 0.999)],
    "clip_param": [tune.uniform(0.01, 0.99)],
    "train_batch_size": [1_000],
    "env": ['mountain_car', 'acrobot'],
    "env_config": [{'g_factor': 9.81/9.81, 'name': 'earth'}],
    "num_workers": [0],
    "recreate_failed_workers": [True],
    "max_num_worker_restarts": [20],
    "delay_between_worker_restarts_s": [30],
    "evaluation_interval": [1],
    "always_attach_evaluation_results": [True],
})


"""
Algorithm Configs
"""

algorithm = OrderedDict({"algorithm": ['PPO']})

"""
tune_config

"""

scheduler_config_log = OrderedDict({
    "time_attr": "timesteps_total",
    "perturbation_interval": 5_000,
    "hyperparam_bounds": {
            "lambda": [0.9, 0.999],
            "clip_param": [0.01, 0.99],
            "lr": [1e-6, 1e-2],
    },
    "log_scale_hyperparam": ["lr"],
    "synch": True,
    # "use_hp_initializer": True,
    "custom_explore_fn" : get_float_transformer(hyperparameters),
    # TabPFN-3.5, pinned so a TabPFN upgrade cannot silently change the surrogate. Needs a PriorLabs token.
    "tabpfn_kwargs": {"model_version": "v3.5"},
})

tune_config = OrderedDict({
    "metric": ["evaluation/sampler_results/episode_reward_mean"],
    "mode": ["max"],
    "scheduler": [
        dict(type='logtabpfnpb2', **scheduler_config_log),
    ],
    "num_samples": [8],
})

"""
Runconfig
"""
run_config = OrderedDict({
    "stop": [{"timesteps_total": 20_000}],
    "verbose": [4],
    "log_to_file": [True],
    "failure_config": [FailureConfig(
        max_failures=1
    )]
})


combined_config = OrderedDict({
    "seed": seed,
    "param_space": param_space,
    "algorithm": algorithm,
    "tune_config": tune_config,
    "run_config": run_config,
})
