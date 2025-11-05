from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import gymnasium as gym
    from hydra.core.config_store import DictConfig

    from src.core.manager_term_base import ManagerTermBase


class ManagerBase(ABC):
    """Base class for all managers."""

    def __init__(self, env: gym.Env, config: DictConfig):
        self.env = env
        self.config = config

        self._terms: dict[str, ManagerTermBase] = self._init_terms()

    @abstractmethod
    def _init_terms(self):
        """Prepare terms information from the configuration object."""
        raise NotImplementedError

    @property
    def term_names(self) -> list[str]:
        """Name of active terms."""
        return list(self._terms.keys())

    @property
    def terms(self) -> dict[str, ManagerTermBase]:
        """Terms of the manager."""
        return self._terms
