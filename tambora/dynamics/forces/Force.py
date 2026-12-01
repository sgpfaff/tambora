from abc import ABC, abstractmethod
import numpy as np


class Force(ABC):
    """Root of all forces acting on N-body particles.

    Forces come in two kinds:

    * :class:`ExternalForce`: a field from outside that acts on each particle, e.g. a
      galpy potential or drag. Called as ``acc(pos, vel, mass, t)``, and added with ``+``.
    * :class:`~.SelfGravityForce`: the particles' pull on each other, given to
      ``Sim(solver=...)``. Called as ``acc(pos, mass, eps)``.

    An external force with a potential is an :class:`~.ExternalConservativeForce`.

    A force may be shared between Sims, so it shouldn't keep state between calls.
    """

    def save_problem(self):
        """Why ``save`` would fail, if that's known without trying, else None."""
        return None

    def save(self):
        """This force as a record a saved run can hold, or None if it can't be saved.

        A record is a dict of plain values, arrays and bytes. ``load`` rebuilds the force from it.
        """
        return None

    @classmethod
    def load(cls, record):
        """The force that ``save`` made *record* from."""
        raise NotImplementedError(f"{cls.__name__} forces can't be loaded.")


class ExternalForce(Force):
    """A force (field) from outside that acts on the particles.

    Subclass it for a force of your own, e.g. drag, with ``acc(pos, vel, mass, t)``.

    The run calls :meth:`_eval_acc` with the full ``(pos, vel, mass, t)``. A subclass whose
    ``acc`` takes less, e.g. ``acc(pos, t)`` for a potential, maps the call onto it.

    External forces add with ``+``::

        combined = ExternalPotential(nfw) + ExternalPotential(disk)
    """

    @abstractmethod
    def acc(self, pos: np.ndarray, vel: np.ndarray, mass: np.ndarray, t) -> np.ndarray:
        """Acceleration on each particle, shape ``(N, 3)``, internal units."""
        ...

    def _eval_acc(self, pos: np.ndarray, vel: np.ndarray, mass: np.ndarray, t) -> np.ndarray:
        return self.acc(pos, vel, mass, t)

    def _dedup_key(self):
        """Identity used by ``Sim.add_force`` to reject duplicates.

        Return a hashable/comparable key built from the force's meaningful
        configuration; two forces with equal, non-``None`` keys are treated as
        duplicates. The default is ``None`` which opts out of dedup entirely.
        Never key on mutable state.
        """
        return None

    def __add__(self, other: "ExternalForce") -> "ExternalForce":
        if not isinstance(other, ExternalForce):
            return NotImplemented
        from .CompositeForce import CompositeForce
        return CompositeForce([self, other])


class NullForce(ExternalForce):
    """No-op external force. Used as an empty external slot."""

    def acc(self, pos, vel, mass, t):
        return np.zeros_like(pos)

    def potential(self, pos, vel, mass, t):
        return np.zeros(pos.shape[0])

    def acc_and_potential(self, pos, vel, mass, t):
        return self.acc(pos, vel, mass, t), self.potential(pos, vel, mass, t)
