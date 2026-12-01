from typing import List, Tuple
import numpy as np
from .Force import Force, ExternalForce
from .external_force.ExternalConservativeForce import ExternalConservativeForce


def _flatten(forces: List[Force]) -> List[Force]:
    """Flatten nested composites so ``(a + b) + c`` and ``a + (b + c)`` agree."""
    out: List[Force] = []
    for f in forces:
        if isinstance(f, _CompositeMixin):
            out.extend(f.members)
        else:
            out.append(f)
    return out


class _CompositeMixin:
    """Shared state for both composite variants. Not used directly."""

    members: List[Force]

    def __init__(self, members: List[Force]):
        self.members = members

    # def _c_handle(self):
    #     # Return a single C handle iff every member has one. Building the
    #     # iterating-shim handle is part of the C-fast-path work; for now
    #     # just signal "not all C-backed" whenever any member returns None.
    #     if any(f._c_handle() is None for f in self.members):
    #         return None
    #     # Placeholder: construct a composite C handle here when the C
    #     # integrator path lands. Until then, the auto resolver treats this
    #     # as "not all C-backed" because there is no shim.
    #     return None


class _CompositePlain(_CompositeMixin, ExternalForce):
    """Composite of external forces without a potential."""
    def acc(self, pos, vel, mass, t):
        if not self.members:
            return np.zeros_like(pos)
        a = self.members[0].acc(pos, vel, mass, t)
        for f in self.members[1:]:
            a = a + f.acc(pos, vel, mass, t)
        return a

class _CompositeConservative(_CompositeMixin, ExternalConservativeForce):
    """Composite of only-conservative members: itself a conservative external force."""
    def acc(self, pos, t):
        if not self.members:
            return np.zeros_like(pos)
        a = self.members[0].acc(pos, t)
        for f in self.members[1:]:
            a = a + f.acc(pos, t)
        return a

    def potential(self, pos, t):
        if not self.members:
            return np.zeros(pos.shape[0])
        p = self.members[0].potential(pos, t)
        for f in self.members[1:]:
            p = p + f.potential(pos, t)
        return p

    def acc_and_potential(self, pos, t):
        if not self.members:
            return np.zeros_like(pos), np.zeros(pos.shape[0])
        a, p = self.members[0].acc_and_potential(pos, t)
        for f in self.members[1:]:
            a_i, p_i = f.acc_and_potential(pos, t)
            a, p = a + a_i, p + p_i
        return a, p


def CompositeForce(members: List[Force]) -> Force:
    """Combine external forces of one kind. Returned by :meth:`ExternalForce.__add__`.

    Forces with a potential (:class:`~.ExternalConservativeForce`) make a
    :class:`_CompositeConservative`, and forces without one a :class:`_CompositePlain`.
    """
    flat = _flatten(members)
    with_potential = [isinstance(f, ExternalConservativeForce) for f in flat]
    if all(with_potential):
        return _CompositeConservative(flat)
    if not any(with_potential):
        return _CompositePlain(flat)
    raise TypeError("A force with a potential and one without can't be added together. "
                    "Add each to the Sim with add_force.")
