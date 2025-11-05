from dataclasses import dataclass, field
from typing import Dict

from config.rewards.reward_terms_cfg import (
    CollisionPenaltyConfig,
    DrivingOnSidewalksConfig,
    EgoIsTooFastConfig,
    GoalImprovementRewardConfig,
    GoalReachedRewardConfig,
    IllegalLaneInvasionsConfig,
    RedLightViolationConfig,
    RewardTermConfigBase,
    TimePenaltyConfig,
    TooSlowPenaltyConfig,
)


def _default_reward_terms():
    """Default factory for reward terms."""
    return {
        "TimePenalty": TimePenaltyConfig(),
        "GoalImprovementReward": GoalImprovementRewardConfig(),
        "GoalReachedReward": GoalReachedRewardConfig(),
        "CollisionPenalty": CollisionPenaltyConfig(),
        "IllegalLaneInvasions": IllegalLaneInvasionsConfig(),
        "RedLightViolation": RedLightViolationConfig(),
        "EgoIsTooFast": EgoIsTooFastConfig(),
        "TooSlowPenalty": TooSlowPenaltyConfig(),
        "DrivingOnSidewalks": DrivingOnSidewalksConfig(),
    }


@dataclass
class RewardManagerConfigBase:
    """Config for reward manager"""

    _target_: str = "src.envs.reward.reward_manager.RewardManager"
    reward_terms: Dict[str, RewardTermConfigBase] = field(default_factory=dict)


@dataclass
class RewardManagerConfig(RewardManagerConfigBase):
    """Default RewardManagerConfig with all reward terms configured."""

    reward_terms: Dict[str, RewardTermConfigBase] = field(default_factory=_default_reward_terms)
