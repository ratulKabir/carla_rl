from dataclasses import dataclass, field
from typing import Dict

import config.rewards.reward_terms_cfg as reward_terms_cfg


def _default_reward_terms():
    """Default factory for reward terms."""
    return {
        "TimePenalty": reward_terms_cfg.TimePenaltyConfig(),
        "GoalImprovementReward": reward_terms_cfg.GoalImprovementRewardConfig(),
        "GoalReachedReward": reward_terms_cfg.GoalReachedRewardConfig(),
        "CollisionPenalty": reward_terms_cfg.CollisionPenaltyConfig(),
        "IllegalLaneInvasions": reward_terms_cfg.IllegalLaneInvasionsConfig(),
        "RedLightViolation": reward_terms_cfg.RedLightViolationConfig(),
        "EgoIsTooFast": reward_terms_cfg.EgoIsTooFastConfig(),
        "TooSlowPenalty": reward_terms_cfg.TooSlowPenaltyConfig(),
        "DrivingOnSidewalks": reward_terms_cfg.DrivingOnSidewalksConfig(),
    }


@dataclass
class RewardManagerConfigBase:
    """Config for reward manager"""

    _target_: str = "src.envs.reward.reward_manager.RewardManager"
    reward_terms: Dict[str, reward_terms_cfg.RewardTermConfigBase] = field(default_factory=dict)


@dataclass
class RewardManagerConfig(RewardManagerConfigBase):
    """Default RewardManagerConfig with all reward terms configured."""

    reward_terms: Dict[str, reward_terms_cfg.RewardTermConfigBase] = field(default_factory=_default_reward_terms)
