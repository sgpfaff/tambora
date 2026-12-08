from typing import Optional
from ..forces.Force import ExternalForce
from ..forces.external_force import ExternalConservativeForce
from ..forces.self_gravity import SelfGravityForce
from .BaseIntegrator import BaseIntegrator, StepResult
import dataclasses
import numpy as np

class Leapfrog(BaseIntegrator):
    """Kick-drift-kick leapfrog, second order.

    A velocity-dependent base force is evaluated at a predicted end-of-step velocity for
    its second half kick, then recomputed at the end state for the step result and the
    next step (GADGET-4, Springel et al. 2021, section 5.7.2; Phantom, Price et al. 2018,
    section 2.3.1).
    """

    def __init__(self):
        self._last_conserv_acc = None
        self._last_base_acc = None

    def step(
        self,
        pos: np.ndarray,
        vel: np.ndarray,
        mass: np.ndarray,
        t: float,
        dt: float,
        self_gravity_force: SelfGravityForce,
        conserv_ext_force: ExternalConservativeForce,
        base_ext_force: ExternalForce,
        eps=None,
        t_new=None,
    ) -> StepResult:
        
        # --- base force half-kick -------------------------------------------------------
        a_base_0 = self._initial_base_acc(pos, vel, mass, t, base_ext_force)
        vel = vel + a_base_0 * dt / 2

        # --- conservative force half-kick -----------------------------------------------
        a_cons_0 = self._initial_conservative_acc(pos, mass, t, self_gravity_force, conserv_ext_force, eps)
        vel_half = vel + a_cons_0 * dt / 2

        # --- full step drift ------------------------------------------------------------
        pos_new = pos + vel_half * dt
        t_new = t + dt if t_new is None else t_new

        # --- conservative force half-kick -----------------------------------------------
        sg_acc, sg_pot, conserv_ext_acc = self._eval_conservative(pos_new, mass, t_new,
            self_gravity_force, conserv_ext_force, eps
        )
        a_cons_1 = sg_acc + conserv_ext_acc
        self._last_conserv_acc = a_cons_1
        vel = vel_half + a_cons_1 * dt / 2

        # --- base force half-kick ------------------------------------------------------
        # The base force may depend on the velocity this kick is still updating, so
        # evaluate it at a prediction of the end velocity, then recompute it at the
        # end state for the step result and the next step.
        vel_star = vel + a_base_0 * dt / 2
        vel_new = vel + base_ext_force.acc(pos_new, vel_star, mass, t_new) * dt / 2
        base_acc_new = base_ext_force.acc(pos_new, vel_new, mass, t_new)
        self._last_base_acc = base_acc_new
        
        return StepResult(pos_new, vel_new, mass, t_new, 
                          sg_acc, sg_pot, conserv_ext_acc, base_acc_new)

    def _initial_conservative_acc(self, pos, mass, t, sg_force, ext_force, eps=None):
        """Acc for the first half-kick of a step. Lazily computed and cached."""
        if self._last_conserv_acc is None:
            sg_acc, _, ext_acc = self._eval_conservative(pos, mass, t, sg_force, ext_force, eps)
            self._last_conserv_acc = sg_acc + ext_acc
        return self._last_conserv_acc

    def _initial_base_acc(self, pos, vel, mass, t, base_force):
        if self._last_base_acc is None:
            self._last_base_acc = base_force.acc(pos, vel, mass, t)
        return self._last_base_acc

    def reset(self):
        self._last_conserv_acc = None
        self._last_base_acc = None
