from __future__ import annotations

from typing import Dict, List, TYPE_CHECKING
from collections import defaultdict
from omegaconf import DictConfig
from src.core.hydra import instantiate_frozen

if TYPE_CHECKING:
    from src.envs.reward.reward_term_base import RewardTerm
    import gymnasium as gym



class RewardManager:
    """
    A class allowing the composition of reward functions, by weighting the reward sub-functions.
    """
    def __init__(self, env: gym.Env, reward_terms: Dict[str, DictConfig]) -> None:
        """
        Create a composite reward function.
        @param reward_terms: a dictionary mapping term names to their arguments as dicts
        """
        # Functional
        self._env = env
        self.reward_term_cfgs = reward_terms
        self.reward_terms: dict[str, RewardTerm] = self._init_terms()
        
        # Logging 
        self.stepwise_logs: defaultdict[str, float] = defaultdict(lambda: 0.0)
        self.cumulative_logs: defaultdict[str, float] = defaultdict(lambda: 0.0)
        self.episodic_logs: defaultdict[str, List[float]] = defaultdict(lambda: [])

    def reset(self):
        """
        Reset the manager and its terms. Triggered at every environment reset.
        """
        for term_name, term in self.reward_terms.items():
            term.reset()
            self.episodic_logs[term_name].append(
                self.cumulative_logs[term_name]
            )
            self.cumulative_logs[term_name] = 0.0
            self.stepwise_logs[term_name] = 0.0

    def compute(self) -> float:
        """
        Compute the step reward, summing all the reward terms computations.
        @return: the full step reward.
        """
        full_reward = 0.0
        for term_name, term in self.reward_terms.items():
            term_reward = term.compute()
            full_reward += term_reward
            
            # Logging
            self.stepwise_logs[term_name] = term_reward
            self.cumulative_logs[term_name] += term_reward
        
        return full_reward

    def _init_terms(self) -> dict[str, RewardTerm]:
        """
        Initialize the reward terms.
        @return: A mapping between the name and the object.
        """
        reward_terms = {}
        for term_key, term_cfg in self.reward_term_cfgs.items():

            # Ensure _target_ exists
            if "_target_" not in term_cfg:
                raise ValueError(f"Missing _target_ in reward term config for {term_key}")
            
            # Use instantiate_frozen directly
            reward_terms[term_key] = instantiate_frozen(term_cfg, env=self._env)
        
        return reward_terms