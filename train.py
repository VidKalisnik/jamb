import gymnasium as gym
import numpy as np
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure
import os
from glob import glob

class ActionCounterWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.action_counts = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.action_counts = np.zeros(3, dtype=int)
        return obs, info

    def step(self, action):
        if self.action_counts is None:
            self.action_counts = np.zeros(3, dtype=int)
        self.action_counts[action[0]] += 1

        obs, reward, terminated, truncated, info = self.env.step(action)

        if terminated or truncated:
            # Log action counts
            info["action_counts"] = self.action_counts.copy()
            # Log total score
            game = getattr(self.env.unwrapped, "game", None)
            if game is not None and hasattr(game, "total_score"):
                info["total_score"] = game.total_score()

        return obs, reward, terminated, truncated, info

def mask_fn(env):
    mask = env.action_masks()
    # Flatten mask if it's multi-dimensional (e.g., shape (n,1) or (1,n))
    mask = np.concatenate(mask)
    # Flatten if needed (though concatenate should already give you 1D)
    if mask.ndim > 1:
        mask = mask.flatten()

    return mask

# -----------------------------
# Training script
# -----------------------------
from stable_baselines3 import PPO, A2C
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from env import JambEnv
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train RL agent for JambEnv.")
    parser.add_argument("--timesteps", type=int, default=1_000_000, help="Number of training timesteps")
    parser.add_argument("--model", choices=["PPO", "A2C", "MaskablePPO"], default="PPO", help="RL algorithm to use")
    parser.add_argument("--load", type=str, default=None, help="Path to a pre-trained model to load")
    args = parser.parse_args()

    env = JambEnv()
    env = ActionMasker(env, action_mask_fn=mask_fn)
    env = ActionCounterWrapper(env)
    env = Monitor(env)

    # Configure TensorBoard logging
    # Create a unique log directory per model and version
    base_log_dir = "./tensorboard"
    model_log_dir = os.path.join(base_log_dir, args.model)
    os.makedirs(model_log_dir, exist_ok=True)

    # Find the next available version number
    existing_versions = [int(os.path.basename(d).replace("version_", "")) 
                         for d in glob(os.path.join(model_log_dir, "version_*")) 
                         if os.path.basename(d).replace("version_", "").isdigit()]
    next_version = max(existing_versions, default=0) + 1
    tmp_path = os.path.join(model_log_dir, f"version_{next_version}")
    os.makedirs(tmp_path, exist_ok=True)
    new_logger = configure(tmp_path, ["stdout", "tensorboard"])

    # Decide whether to load an existing model or create a new one
    model = None
    if args.load:
        try:
            print(f"Attempting to load model from: {args.load}")
            if args.model == "PPO":
                model = PPO.load(args.load, env=env)
            elif args.model == "A2C":
                model = A2C.load(args.load, env=env)
            elif args.model == "MaskablePPO":
                # MaskablePPO from sb3_contrib follows the same API
                model = MaskablePPO.load(args.load, env=env)
            print(f"Loaded model from {args.load}")
        except Exception as e:
            print(f"Failed to load model from {args.load}: {e}\nA new model will be created.")
            model = None

    if model is None:
        if args.model == "PPO":
            model = PPO("MultiInputPolicy", env, verbose=1, tensorboard_log=tmp_path)
        elif args.model == "A2C":
            model = A2C("MultiInputPolicy", env, verbose=1, tensorboard_log=tmp_path)
        elif args.model == "MaskablePPO":
            model = MaskablePPO("MultiInputPolicy", env, verbose=1, tensorboard_log=tmp_path)
        else:
            raise ValueError("Unsupported model type")

    model.set_logger(new_logger)

    # Custom callback to log action counts to TensorBoard every episode
    from stable_baselines3.common.callbacks import BaseCallback


    class ActionLoggingCallback(BaseCallback):
        def __init__(self, verbose=0):
            super().__init__(verbose)

        def _on_step(self) -> bool:
            infos = self.locals.get("infos", [])
            for info in infos:
                if "action_counts" in info:
                    counts = info["action_counts"]
                    self.logger.record("action/0", counts[0])
                    self.logger.record("action/1", counts[1])
                    self.logger.record("action/2", counts[2])

                if "total_score" in info:
                    self.logger.record("game/total_score", info["total_score"])
            return True


    model.learn(total_timesteps=args.timesteps, callback=ActionLoggingCallback())
    # Create models directory if it doesn't exist
    os.makedirs("models", exist_ok=True)
    # Find next available version for model saving
    model_files = glob(f"models/{args.model}_jamb_v*")
    existing_versions = [
        int(f.split("_v")[-1]) for f in model_files if f.split("_v")[-1].isdigit()
    ]
    next_model_version = max(existing_versions, default=0) + 1
    model.save(f"models/{args.model}_jamb_v{next_model_version}")
