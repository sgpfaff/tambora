from abc import ABC


class Conservative(ABC):
    """Marks a force that is the gradient of a scalar potential.

    It has a ``potential``, used for energy, and doesn't depend on velocity, which lets
    symplectic integrators evaluate it once at the drifted position. An external force
    with a potential subclasses :class:`~.ExternalConservativeForce`.
    """
