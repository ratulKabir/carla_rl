from dataclasses import dataclass

from omegaconf import MISSING


@dataclass
class RewardTermConfigBase:
    """Config for reward term.
    Attributes:
        weight: The weight of the reward term.
    """

    _target_: str = MISSING
    weight: float = MISSING


@dataclass
class TimePenaltyConfig(RewardTermConfigBase):
    """Config for TimePenalty reward term."""

    _target_: str = "src.envs.reward.reward_terms.TimePenalty"
    weight: float = 1.0


@dataclass
class GoalImprovementRewardConfig(RewardTermConfigBase):
    """Config for GoalImprovementReward reward term."""

    _target_: str = "src.envs.reward.reward_terms.GoalImprovementReward"
    weight: float = 1.0


@dataclass
class GoalReachedRewardConfig(RewardTermConfigBase):
    """Config for GoalReachedReward reward term.
    Attributes:
        goal_threshold: The threshold for reaching the goal location (in meters).
    """

    _target_: str = "src.envs.reward.reward_terms.GoalReachedReward"
    weight: float = 50.0
    goal_threshold: float = 0.5


@dataclass
class CollisionPenaltyConfig(RewardTermConfigBase):
    """Config for CollisionPenalty reward term."""

    _target_: str = "src.envs.reward.reward_terms.CollisionPenalty"
    weight: float = 25.0


@dataclass
class IllegalLaneInvasionsConfig(RewardTermConfigBase):
    """Config for IllegalLaneInvasions reward term."""

    _target_: str = "src.envs.reward.reward_terms.IllegalLaneInvasions"
    weight: float = 25.0


@dataclass
class RedLightViolationConfig(RewardTermConfigBase):
    """Config for RedLightViolation reward term."""

    _target_: str = "src.envs.reward.reward_terms.RedLightViolation"
    weight: float = 1.0


@dataclass
class EgoIsTooFastConfig(RewardTermConfigBase):
    """Config for EgoIsTooFast reward term.
    Attributes:
        max_speed: The maximum speed at which the agent is allowed to drive (in m/s).
    """

    _target_: str = "src.envs.reward.reward_terms.EgoIsTooFast"
    weight: float = 1.0
    max_speed: float = 8.333


@dataclass
class TooSlowPenaltyConfig(RewardTermConfigBase):
    """Config for TooSlowPenalty reward term.
    Attributes:
        min_speed: The minimum speed at which the agent must drive (in m/s).
        goal_threshold: The threshold for reaching the goal location (in meters).
    """

    _target_: str = "src.envs.reward.reward_terms.TooSlowPenalty"
    weight: float = 1.0
    min_speed: float = 6.944
    goal_threshold: float = 0.5


@dataclass
class DrivingOnSidewalksConfig(RewardTermConfigBase):
    """Config for DrivingOnSidewalks reward term."""

    _target_: str = "src.envs.reward.reward_terms.DrivingOnSidewalks"
    weight: float = 25.0
