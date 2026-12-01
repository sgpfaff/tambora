from ..Force import ExternalForce
from abc import abstractmethod
from typing import Tuple
import numpy as np


class ExternalConservativeForce(ExternalForce):
    """External force derived from a fixed scalar potential.

    The field is imposed from outside the system, so both acceleration and
    potential are functions of position and time alone — independent of the
    particle ensemble's masses. Concrete examples: galpy potentials, the
    linear tidal field.

    Its potential counts towards the energy, and the run evaluates it once per
    step, at the drifted positions, since it doesn't depend on velocity.
    """

    @abstractmethod
    def acc(self, pos: np.ndarray, t) -> np.ndarray: ...
    @abstractmethod
    def potential(self, pos: np.ndarray, t) -> np.ndarray: ...

    def acc_and_potential(self, pos: np.ndarray, t) -> Tuple[np.ndarray, np.ndarray]:
        return self.acc(pos, t), self.potential(pos, t)

    def _eval_acc(self, pos, vel, mass, t):
        return self.acc(pos, t)
    def _eval_potential(self, pos, vel, mass, t):
        return self.potential(pos, t)
    def _eval_acc_and_potential(self, pos, vel, mass, t):
        return self.acc_and_potential(pos, t)
