from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from src.core.manager_base import ManagerBase
from src.envs.observations.observation_terms.observation_terms_lib import (
    ObservationTermsLib,
)

if TYPE_CHECKING:
    import gymnasium as gym
    from hydra.core.config_store import DictConfig

    from .observation_terms.observation_term_base import ObservationTermBase


class ObservationManager(ManagerBase[ObservationTermBase]):
    """Manager for the observation space."""

    def __init__(self, env: gym.Env, config: DictConfig):
        super().__init__(env, config)

        self._terms: dict[str, ObservationTermBase]
        self.observation_space = self._build_space()

    def _init_terms(self) -> dict[str, ObservationTermBase]:
        """
        Initialize the reward terms.
        @return: A mapping between the name and the object.
        """
        observation_terms = {}
        for term_class_name, term_cfg in self.config.observation_term_cfgs.items():
            term_cls = getattr(ObservationTermsLib, term_class_name)
            observation_terms[term_class_name] = term_cls(env=self.env, **term_cfg)

        return observation_terms

    def _build_space(self) -> gym.spaces.Space:
        """
        Build the observation space.
        @return: The observation space.
        """
        term_dims_dicts: dict[str, tuple[int, ...]] = {term_name: tuple(term.shape[1:]) for term_name, term in self._terms.items()}
        space = gym.spaces.Dict(term_dims_dicts)

        if self.config.concatenate_terms:
            try:
                # If they are not concatenatable, raise an error. (eg. have different shapes)
                term_dims_tensor = torch.stack([torch.tensor(dims, device="cpu") for dims in term_dims_dicts.values()], dim=0)

                # If the observations are multiple dimensions (eg. images), raise an error.
                # TODO(FU): Add support for concatenation of multiple dimensions, when we'll need it (maybe).
                # https://github.com/isaac-sim/IsaacLab/blob/64a97f205fd14830f5df9759ce3e44b7515ef8f5/source/isaaclab/isaaclab/managers/observation_manager.py#L92
                if len(term_dims_tensor.shape) > 1:
                    raise NotImplementedError("Concatenation of observation terms is not supported for terms with more than one dimension.")

                observation_dims = torch.sum(term_dims_tensor, dim=0)
                space = gym.spaces.Box(
                    low=-torch.inf,
                    high=torch.inf,
                    shape=observation_dims,
                    dtype=torch.float32,
                )

            except RuntimeError:
                raise RuntimeError(
                    f"Unable to concatenate observation terms"
                    f" The shapes of the terms are: {term_dims_dicts}."
                    " Please ensure that the shapes are compatible for concatenation."
                    " Otherwise, set 'concatenate_terms' to False in the observation configuration."
                )

        return space
