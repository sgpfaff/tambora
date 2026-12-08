from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
from ..forces.Force import ExternalForce
from ..forces.external_force import ExternalConservativeForce
from ..forces.self_gravity.SelfGravity import SelfGravityForce
import numpy as np

@dataclass
class StepResult:
    pos: np.ndarray
    vel: np.ndarray
    mass: np.ndarray
    t: float
    self_acc: np.ndarray  # (N, 3) or None
    self_pot: np.ndarray  # (N,)   or None
    conserv_ext_acc:  np.ndarray  # (N, 3) or None
    base_ext_acc: np.ndarray # (N, 3) or None
    step: int = 0


class BaseIntegrator(ABC):
    """Abstract base for time integrators.

    A concrete integrator advances a State by one timestep given a
    self-gravity Force and an external Force (either may be None). It
    returns a StepResult containing the new state and per-component
    accelerations. The driver loop in _integrate() owns timing and output
    cadence — the integrator only does math.
    """

    @abstractmethod
    def step(
        self,
        pos: np.ndarray,
        vel: np.ndarray,
        mass: np.ndarray,
        t: float,
        dt: float,
        self_gravity_force: SelfGravityForce,
        conserv_ext_force: ExternalConservativeForce,
        base_external_force: ExternalForce,
        eps=None,
        t_new=None,
    ) -> StepResult:
        """Advance the state by *dt* from time *t*; *t_new* is the end time (default t + dt)."""
        ...
    
    def _eval_conservative(
        self,
        pos: np.ndarray,
        mass: np.ndarray,
        t,
        self_gravity_force: SelfGravityForce,
        cons_ext_force: ExternalConservativeForce,
        eps=None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate self-gravity and conservative external forces.

        Returns ``(sg_acc, sg_pot, ext_acc)``. Self-gravity uses the one-pass
        acc+potential entry point so falcON / direct summation don't sweep twice.
        """
        sg_acc, sg_pot = self_gravity_force.acc_and_potential(pos, mass, eps)
        ext_acc = cons_ext_force.acc(pos, t)
        return sg_acc, sg_pot, ext_acc
    
    def reset(self):
        """Clear cached state (e.g. previous-step accelerations)."""
        pass

    def save(self):
        """The integrator's own settings, as plain values for the run record."""
        return {}