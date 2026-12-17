"""Evaluation overrides: temporal ensembling and multi-checkpoint action ensemble.

Environment overrides (all optional):
  OPT_CKPTS       comma-separated checkpoint paths for action averaging
  OPT_TEMPORAL_M  temporal-ensemble weight decay; 0 disables (baseline queue mode)
  OPT_PLAN_EVERY  replanning period in steps when temporal ensemble is enabled (default 1)
  OPT_EXEC_HORIZON  execution queue length when temporal ensemble is disabled
"""
import math
import os
from collections import deque

import numpy as np
import torch

from eval_roll_jepa import MAX_STEPS, LiberoJEPA5BPTTEvaluator
from models.policy import create_jepa_model
from utils.libero_env_roll_jepa import get_libero_dummy_action
from utils.image_preprocess_roll_jepa import rotate_libero_rgb


class OptEvaluator(LiberoJEPA5BPTTEvaluator):
    def __init__(self, config_path, checkpoint_path, task_suite_name, seed):
        super().__init__(config_path, checkpoint_path, task_suite_name, seed)
        paths = [p.strip() for p in os.environ.get("OPT_CKPTS", "").split(",") if p.strip()]
        self.models = []
        for path in paths:
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            model = create_jepa_model(self.config, self.task_names, self.config.dataset.norm_stats_path)
            model.load_state_dict(checkpoint["model_state_dict"])
            model.to(self.device, torch.float32)
            model.eval()
            self.models.append(model)
        if not self.models:
            self.models = [self.model]
        self.temporal_m = float(os.environ.get("OPT_TEMPORAL_M", "0") or 0)
        self.plan_every = int(os.environ.get("OPT_PLAN_EVERY", "1") or 1)
        self.exec_horizon = int(
            os.environ.get("OPT_EXEC_HORIZON", "0") or self.config.inference.action_execution_horizon
        )

    def _predict_actions(self, obs, task_id):
        pixel_values, state, task_ids = self._observation_to_batch(obs, task_id)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
            outputs = [model(pixel_values, state, task_ids)["action"] for model in self.models]
            prediction = torch.stack(outputs, dim=0).mean(dim=0)
            actions = self.model.denormalize_action(prediction)[0].cpu().numpy()
        return actions

    def _post(self, action):
        action = np.asarray(action, dtype=np.float32).copy()
        if self.config.inference.binarize_gripper:
            action[-1] = 1.0 if action[-1] > 0.0 else -1.0
        else:
            action[-1] = np.clip(action[-1], -1.0, 1.0)
        return action

    def run_episode(self, env, task_id, initial_state, max_steps, *, save_video=True):
        env.seed(0)
        env.reset()
        obs = env.set_init_state(initial_state)
        action_queue = deque()
        replay_images = []
        success = False
        phase = 0
        chunks = []
        for step in range(max_steps + 10):
            if step < 10:
                obs, _, _, _ = env.step(get_libero_dummy_action())
                continue
            if save_video:
                replay_images.append(rotate_libero_rgb(obs["agentview_image"], "agentview"))
            if self.temporal_m > 0:
                if phase % self.plan_every == 0:
                    chunks.append((self._predict_actions(obs, task_id), phase))
                chunks = [c for c in chunks if phase - c[1] < len(c[0])]
                num = 0.0
                den = 0.0
                for chunk, start in chunks:
                    age = phase - start
                    if 0 <= age < len(chunk):
                        weight = math.exp(-self.temporal_m * age)
                        num = num + weight * chunk[age]
                        den += weight
                action = self._post(num / den)
            else:
                if not action_queue:
                    actions = self._predict_actions(obs, task_id)
                    action_queue.extend(actions[: self.exec_horizon])
                action = self._post(action_queue.popleft())
            phase += 1
            obs, _, done, _ = env.step(action.tolist())
            if done:
                success = True
                break
        return success, replay_images
