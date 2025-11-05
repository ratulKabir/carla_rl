from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Generic, TypeVar

if TYPE_CHECKING:
    import gymnasium as gym
    from hydra.core.config_store import DictConfig

    from src.core.manager_term_base import ManagerTermBase

ManagerTermBaseType = TypeVar("ManagerTermBaseType", bound="ManagerTermBase")


class ManagerBase(ABC, Generic[ManagerTermBaseType]):
    """Base class for all managers."""

    def __init__(self, env: gym.Env, config: DictConfig):
        self.env = env
        self.config = config

        self._terms: dict[str, ManagerTermBaseType] = self._init_terms()

    @abstractmethod
    def _init_terms(self):
        """Prepare terms information from the configuration object."""
        raise NotImplementedError

    @property
    def term_names(self) -> list[str]:
        """Name of active terms."""
        return list(self._terms.keys())

    @property
    def terms(self) -> dict[str, ManagerTermBaseType]:
        """Terms of the manager."""
        return self._terms
