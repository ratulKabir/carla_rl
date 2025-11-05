from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING

from src.core.manager_term_base import ManagerTermBase

if TYPE_CHECKING:
    import gymnasium as gym
    import torch
    from hydra.core.config_store import DictConfig


class ObservationTermBase(ManagerTermBase):
    """Base class for observation terms."""

    def __init__(self, env: gym.Env, config: DictConfig):
        super().__init__(env, config)

        self._obs_shape: tuple[int, ...] | None = None
        # "enable_corruption", # TODO(FU): Add this.
        # "concatenate_terms",
        # "history_length",
        # "flatten_history_dim",
        # "concatenate_dim",

    @property
    def shape(self) -> tuple[int, ...]:
        """Build the observation space."""
        if self._obs_shape is None:
            self._obs_shape = self.__call__().shape[1:]  # ignore the batch dimension
        return self._obs_shape

    @abstractmethod
    def __call__(self, *args, **kwargs) -> torch.Tensor:
        """Returns the value of the term required by the manager."""
        raise NotImplementedError("The method '__call__' should be implemented by the subclass.")
