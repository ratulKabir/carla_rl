from dataclasses import dataclass, field
from typing import Dict, Any
from hydra.core.config_store import ConfigStore
import config.rewards.reward_term_cfg as reward_term_cfg


def _default_reward_terms():
    """Default factory for reward terms."""
    return {
        "TimePenalty": reward_term_cfg.TimePenaltyConfig(),
        "GoalImprovementReward": reward_term_cfg.GoalImprovementRewardConfig(),
        "GoalReachedReward": reward_term_cfg.GoalReachedRewardConfig(),
        "CollisionPenalty": reward_term_cfg.CollisionPenaltyConfig(),
        "IllegalLaneInvasions": reward_term_cfg.IllegalLaneInvasionsConfig(),
        "RedLightViolation": reward_term_cfg.RedLightViolationConfig(),
        "EgoIsTooFast": reward_term_cfg.EgoIsTooFastConfig(),
        "TooSlowPenalty": reward_term_cfg.TooSlowPenaltyConfig(),
        "DrivingOnSidewalks": reward_term_cfg.DrivingOnSidewalksConfig(),
    }


@dataclass
class RewardManagerConfigBase:
    """ Config for reward manager """
    _target_: str = "src.envs.reward.reward_manager.RewardManager"
    reward_terms: Dict[str, reward_term_cfg.RewardTermConfigBase] = field(default_factory=dict)


@dataclass
class RewardManagerConfig(RewardManagerConfigBase):
    """Default RewardManagerConfig with all reward terms configured."""
    reward_terms: Dict[str, reward_term_cfg.RewardTermConfigBase] = field(default_factory=_default_reward_terms)

