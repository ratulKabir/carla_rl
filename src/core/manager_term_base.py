from abc import ABC
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    import gymnasium as gym
    from hydra.core.config_store import DictConfig


class ManagerTermBase(ABC):
    """Base class for manager terms."""

    def __init__(self, env: gym.Env, config: DictConfig):
        """Initialize the manager term.

        Args:
            cfg: The configuration object.
            env: The environment instance.
        """
        # store the inputs
        self.config = config
        self.env = env

    """
    Properties.
    """

    @property
    def __name__(self) -> str:
        """Return the name of the class or subclass."""
        return str(self.__class__.__name__)

    """
    Operations.
    """

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        """Resets the manager term.

        Args:
            env_ids: The environment ids. Defaults to None, in which case
                all environments are considered.
        """
        pass

    def __call__(self, *args, **kwargs) -> Any:
        """Returns the value of the term required by the manager."""
        raise NotImplementedError("The method '__call__' should be implemented by the subclass.")
