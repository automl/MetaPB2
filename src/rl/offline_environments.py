import gymnasium
from ray.tune.registry import register_env

def register_offline_env(env_name):
    env_class = None
    if env_name == "hopper_dummy":
        env_class = DummyHopperEnv
    else:
        raise ValueError(f"Offline environment {env_name} not recognized.")

    def env_creator(env_config):
        return env_class(env_config)

    register_env(env_name, env_creator)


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