import os
os.environ["LD_LIBRARY_PATH"] = os.environ.get("LD_LIBRARY_PATH", "") + ":/usr/lib/nvidia"

import os
import json
import gymnasium
import ray
from ray import tune, train
from ray.rllib.algorithms.cql import CQLConfig
from ray.tune.registry import register_env
from ray.rllib.offline.json_reader import JsonReader


ENV_NAME = "hopper-medium-v0"
DATA_PATH = "/Users/hogj/Documents/rl/MetaPB2/data/hopper_dummy"

class DummyHopperEnv(gymnasium.Env):
    def __init__(self, env_config=None):
        self.observation_space = gymnasium.spaces.Box(
            low=-float('inf'), high=float('inf'), shape=(11,), dtype='float32'
        )
        self.action_space = gymnasium.spaces.Box(
            low=-1.0, high=1.0, shape=(3,), dtype='float32'
        )
        
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.observation_space.seed(seed)
        obs = self.observation_space.sample()
        return obs, {}

    def step(self, action):
        obs = self.observation_space.sample()
        reward = 0.0
        done = False
        truncated = False
        info = {}
        return obs, reward, done, truncated, info

def env_creator(env_config):
    return DummyHopperEnv(env_config)

register_env("hopper_dummy", env_creator)

def run_training():
    # if data exists
    data_file = os.path.join(DATA_PATH, "data.json")
    if not os.path.exists(data_file):
        print(f"Data file not found at {data_file}")
        return
    
    print(f"Loading data from {DATA_PATH}")
    
    ray.init(local_mode=True)
    print(">>> Ray Initialized.")
    
    def input_creator(ioctx):
        return JsonReader(DATA_PATH, ioctx)

    config = (
        CQLConfig()
        .environment("hopper_dummy")
        .framework("torch")
        .offline_data(
            input_=input_creator,
            actions_in_input_normalized=True,
        )
        .training(
            train_batch_size=256,
            bc_iters=10,
        )
        .evaluation(
            evaluation_interval=1,
            evaluation_duration=1,
            evaluation_num_workers=0, 
        )
        .resources(num_gpus=0)
    )

    print(f">>> Starting CQL training on pre-loaded data...")

    print(config.to_dict())

    tuner = tune.Tuner(
        "CQL",
        param_space=config.to_dict(),
        run_config=train.RunConfig(stop={"training_iteration": 5}, verbose=1),
    )
    tuner.fit()
    print(">>> Training completed!")

if __name__ == "__main__":
    run_training()