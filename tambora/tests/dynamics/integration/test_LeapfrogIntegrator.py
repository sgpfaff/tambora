import pytest
import numpy as np

from tambora.dynamics.integration import _runner
from galpy.util.coords import cyl_to_rect, cyl_to_rect_vec
from tambora.interop._galpy.bridge import _galpy_pot_to_acc_fn, _galpy_pot_to_pot_fn
from tambora.simulation import Sim
from tambora.dynamics import ExternalPotential, DirectSum, NullForce, NullSelfGravity
from tambora.dynamics.forces.CompositeForce import _CompositeConservative
from tambora.dynamics import Leapfrog
from galpy.potential import NFWPotential
from galpy.orbit import Orbit
import astropy.units as u

class TestOrbitConservationLaws:
    @classmethod
    def setup_class(cls):
        t_end = 0.01 * u.Gyr
        dt = 5e-6 * u.Gyr
        integrator = Leapfrog()
        cls.t_end = t_end
        cls.ts = np.arange(0, t_end.value + dt.value, dt.value) * u.Gyr
        pot = NFWPotential(amp=1e13*u.Msun, a=20*u.kpc)
        pot.turn_physical_on()
        R, vR, vT, z, vz, phi = 8., 0.1, 220.0, 0., 0.5, 0.
        pos = np.array([cyl_to_rect(R, phi, z)])
        vel = np.array([(cyl_to_rect_vec(vR, vT, vz, phi) * u.km/u.s).to(u.kpc/u.Gyr).value])
        ext_force = _CompositeConservative([]) + ExternalPotential(pot)
        pos_out, vel_out, cls.ts_out, _, _ = _runner(pos, vel, np.array([1.]), integrator, NullSelfGravity(), ext_force, NullForce(),
                                            0.0, t_end.value, dt.value, dt.value,
                                            return_self_gravity_pot=False, return_self_gravity_acc=False)
        nsnaps, npart = vel_out.shape[:2]
        KE = 0.5 * np.sum(vel_out**2, axis=-1)  # (nsnaps, N)
        PE = ext_force.potential(pos_out.reshape(-1, 3), np.zeros(nsnaps * npart), t=0).reshape(nsnaps, npart)

        cls.E_out = ((KE + PE).squeeze() * u.kpc**2/u.Gyr**2).to(u.km**2/u.s**2).value
        cls.Lz_out = (pos_out[...,0]*vel_out[...,1] - pos_out[...,1]*vel_out[...,0]).squeeze()
        
    def test_energy_conservation(self):
        '''
        Test that total energy is conserved when integrating an orbit in an 
        external potential. Ensures that the integrator is working correctly.
        
        Does not test how the integrator handles self-gravity, which is tested separately.
        '''
        np.testing.assert_allclose(self.E_out, self.E_out[0], rtol=1e-10)
        
    def test_angular_momentum_conservation(self):
        np.testing.assert_allclose(self.Lz_out, self.Lz_out[0], rtol=1e-10)
    
    def test_output_times(self):
        np.testing.assert_allclose(self.ts_out, self.ts.value)

class TestOrbitIntegrationAgainstGalpy:
    @classmethod
    def setup_class(cls):
        t_end = 0.01 * u.Gyr
        dt = 5e-6 * u.Gyr
        integrator = Leapfrog()
        cls.t_end = t_end
        cls.ts = np.arange(0, t_end.value + dt.value, dt.value) * u.Gyr
        pot = NFWPotential(amp=1e13*u.Msun, a=20*u.kpc)
        pot.turn_physical_on()
        R, vR, vT, z, vz, phi = 8., 0.1, 220.0, 0., 0.5, 0.
        pos = np.array([cyl_to_rect(R, phi, z)])
        vel = np.array([(cyl_to_rect_vec(vR, vT, vz, phi) * u.km/u.s).to(u.kpc/u.Gyr).value])
        ext_force = _CompositeConservative([]) + ExternalPotential(pot)
        cls.pos_out, cls.vel_out, cls.ts_out, _, _ = _runner(pos, vel, np.array([1.]), integrator, NullSelfGravity(), ext_force, NullForce(),
                                            0.0, t_end.value, dt.value, dt.value,
                                            return_self_gravity_pot=False, return_self_gravity_acc=False)

        cls.o_galpy = Orbit([R*u.kpc, vR*u.km/u.s, vT*u.km/u.s, z*u.kpc, vz*u.km/u.s, phi*u.rad])
        cls.o_galpy.integrate(cls.ts, pot, method='leapfrog_c', dt=dt)
        cls.o_galpy.turn_physical_on()

        nsnaps, npart = cls.vel_out.shape[:2]
        KE = 0.5 * np.sum(cls.vel_out**2, axis=-1)
        PE = ext_force.potential(cls.pos_out.reshape(-1, 3), np.zeros(nsnaps * npart), t=0).reshape(nsnaps, npart)
        cls.E_out = ((KE + PE).squeeze() * u.kpc**2/u.Gyr**2).to(u.km**2/u.s**2).value
        cls.Lz_out = (cls.pos_out[...,0]*cls.vel_out[...,1] - cls.pos_out[...,1]*cls.vel_out[...,0]).squeeze()
        
    def test_x_against_galpy(self):
        np.testing.assert_allclose(self.pos_out[...,0][...,0], self.o_galpy.x(self.ts, use_physical=True, quantity=False).T, rtol=1e-8), "x position does not match galpy output."
        
    def test_vx_against_galpy(self):
        np.testing.assert_allclose(self.vel_out[...,0][...,0], (self.o_galpy.vx(self.ts, use_physical=True, quantity=False).T * u.km/u.s).to(u.kpc/u.Gyr).value, rtol=1e-6), "Velocity does not match galpy output."

    def test_y_against_galpy(self):
        np.testing.assert_allclose(self.pos_out[...,1][...,0], self.o_galpy.y(self.ts, use_physical=True, quantity=False).T, rtol=1e-6), "y position does not match galpy output."

    def test_vy_against_galpy(self):
        np.testing.assert_allclose(self.vel_out[...,1][...,0], (self.o_galpy.vy(self.ts, use_physical=True, quantity=False).T * u.km/u.s).to(u.kpc/u.Gyr).value, rtol=1e-6), "y velocity does not match galpy output."

    def test_z_against_galpy(self):
        np.testing.assert_allclose(self.pos_out[...,2][...,0], self.o_galpy.z(self.ts, use_physical=True, quantity=False).T, rtol=1e-6), "z position does not match galpy output."

    def test_vz_against_galpy(self):
        np.testing.assert_allclose(self.vel_out[...,2][...,0], (self.o_galpy.vz(self.ts, use_physical=True, quantity=False).T * u.km/u.s).to(u.kpc/u.Gyr).value, rtol=1e-6), "z velocity does not match galpy output."

    def test_energy_against_galpy(self):
        energy_galpy = self.o_galpy.E(self.ts, quantity=True).to(u.km**2/u.s**2).value
        np.testing.assert_allclose(self.E_out, energy_galpy, rtol=1e-6), "Energy does not match galpy output."

    def test_Lz_against_galpy(self):
        Lz_galpy = self.o_galpy.Lz(self.ts, quantity=True).to(u.kpc*u.kpc/u.Gyr).value
        np.testing.assert_allclose(self.Lz_out, Lz_galpy, rtol=1e-6), "Angular momentum does not match galpy output."


# --- Time-dependent forces with a nonzero start time ------------------------------------

from tambora.dynamics.forces import Force
from tambora.dynamics.forces.external_force import ExternalConservativeForce

_G_FIELD = 3.0  # kpc / Gyr^3: field strength grows linearly in time, a(t) = G t x_hat


class _GrowingUniformField(ExternalConservativeForce):
    """Conservative uniform field a(t) = G t x_hat, potential -G t x."""
    def acc(self, pos, t):
        a = np.zeros_like(pos)
        a[:, 0] = _G_FIELD * t
        return a

    def potential(self, pos, t):
        return -_G_FIELD * t * pos[:, 0]


class _GrowingUniformBaseForce(Force):
    """The same field, routed through the non-conservative (base) force path."""
    def acc(self, pos, vel, mass, t):
        a = np.zeros_like(pos)
        a[:, 0] = _G_FIELD * t
        return a


def _leapfrog_kick_exact(t0, dt):
    # Leapfrog's velocity update is the trapezoid rule on a(t):
    # dv = dt/2 * (a(t0) + a(t0 + dt)) = G dt/2 * (2 t0 + dt).
    return _G_FIELD * dt / 2 * (2 * t0 + dt)


class TestTimeDependentForceAtNonzeroT0:
    '''The first half-kick must be evaluated at the actual start time, not t = 0.'''
    t0, dt = 2.0, 0.1
    pos = np.zeros((1, 3))
    vel = np.zeros((1, 3))
    mass = np.ones(1)

    def test_first_step_conservative_force_uses_t0(self):
        result = Leapfrog().step(
            self.pos, self.vel, self.mass, self.t0, self.dt,
            NullSelfGravity(), _CompositeConservative([_GrowingUniformField()]), NullForce())
        np.testing.assert_allclose(result.vel[0, 0], _leapfrog_kick_exact(self.t0, self.dt), rtol=1e-12)

    def test_first_step_base_force_uses_t0(self):
        result = Leapfrog().step(
            self.pos, self.vel, self.mass, self.t0, self.dt,
            NullSelfGravity(), _CompositeConservative([]), _GrowingUniformBaseForce())
        np.testing.assert_allclose(result.vel[0, 0], _leapfrog_kick_exact(self.t0, self.dt), rtol=1e-12)

    def test_runner_velocity_matches_exact_solution(self):
        # Over [t0, t_end] the trapezoid rule is exact for a linear a(t), so the final
        # velocity is the exact integral G/2 (t_end^2 - t0^2), for any step count.
        t_end = self.t0 + 1.0
        _, vel_out, _, _, _ = _runner(
            self.pos, self.vel, self.mass, Leapfrog(), NullSelfGravity(),
            _CompositeConservative([_GrowingUniformField()]), NullForce(),
            self.t0, t_end, self.dt, self.dt,
            return_self_gravity_pot=False, return_self_gravity_acc=False, progress=False)
        np.testing.assert_allclose(vel_out[-1, 0, 0], _G_FIELD / 2 * (t_end**2 - self.t0**2), rtol=1e-12)


# --- Velocity-dependent forces --------------------------------------------------------

class _Drag(Force):
    """a = -gamma v, routed through the base (non-conservative) force path."""
    def __init__(self, gamma):
        self.gamma = gamma

    def acc(self, pos, vel, mass, t):
        return -self.gamma * vel


class _Spring(ExternalConservativeForce):
    """a = -k x, potential k x^2 / 2."""
    def __init__(self, k):
        self.k = k

    def acc(self, pos, t):
        return -self.k * pos

    def potential(self, pos, t):
        return 0.5 * self.k * np.sum(pos**2, axis=-1)


def _end_state(dt, t_end, conserv, base, pos0, vel0):
    """Position and velocity of a single particle at t_end, integrated with step dt."""
    pos, vel, _, _, _ = _runner(
        pos0, vel0, np.ones(1), Leapfrog(), NullSelfGravity(), conserv, base,
        0.0, t_end, dt, t_end,
        return_self_gravity_pot=False, return_self_gravity_acc=False, progress=False)
    return pos[-1, 0], vel[-1, 0]


class TestVelocityDependentForceIsSecondOrder:
    '''Halving dt divides the error by 4 when the base force depends on velocity.

    The base force's second half kick needs the force at the end velocity, which that kick
    is still computing. Evaluating it at a predicted end velocity keeps the step second
    order; evaluating it at the velocity after the gravity kicks (a half kick short) made
    the step first order, and with pure drag exactly forward Euler.
    '''
    dts = np.array([0.1, 0.05, 0.025])
    t_end = 1.0

    def _ratios(self, errors):
        errors = np.asarray(errors)
        return errors[:-1] / errors[1:]

    def test_pure_drag(self):
        # v' = -gamma v from v(0) = 1: v(t) = e^(-gamma t).
        gamma = 0.7
        pos0, vel0 = np.zeros((1, 3)), np.array([[1.0, 0.0, 0.0]])
        errors = [abs(_end_state(dt, self.t_end, _CompositeConservative([]), _Drag(gamma), pos0, vel0)[1][0]
                      - np.exp(-gamma * self.t_end)) for dt in self.dts]
        np.testing.assert_allclose(self._ratios(errors), 4.0, rtol=0.05)

    def test_damped_oscillator(self):
        # x'' = -k x - gamma v from x(0) = 1, v(0) = 0 (underdamped):
        # x = e^(-gamma t/2) (cos wt + gamma/(2w) sin wt), v = -(k/w) e^(-gamma t/2) sin wt.
        k, gamma = 2.0, 0.5
        w = np.sqrt(k - gamma**2 / 4)
        t = self.t_end
        x_exact = np.exp(-gamma * t / 2) * (np.cos(w * t) + gamma / (2 * w) * np.sin(w * t))
        v_exact = -(k / w) * np.exp(-gamma * t / 2) * np.sin(w * t)
        pos0, vel0 = np.array([[1.0, 0.0, 0.0]]), np.zeros((1, 3))
        x_err, v_err = [], []
        for dt in self.dts:
            x, v = _end_state(dt, t, _CompositeConservative([_Spring(k)]), _Drag(gamma), pos0, vel0)
            x_err.append(abs(x[0] - x_exact))
            v_err.append(abs(v[0] - v_exact))
        np.testing.assert_allclose(self._ratios(x_err), 4.0, rtol=0.03)
        np.testing.assert_allclose(self._ratios(v_err), 4.0, rtol=0.03)


class _CountingDrag(_Drag):
    """Drag that counts its evaluations."""
    def __init__(self, gamma):
        super().__init__(gamma)
        self.calls = 0

    def acc(self, pos, vel, mass, t):
        self.calls += 1
        return super().acc(pos, vel, mass, t)


class TestVelocityDependentForceAtEndState:
    '''The step reports the base force at the state it returns, and reuses it next step.

    The second base half kick uses the force at a predicted velocity. Reporting that value
    would hand hooks an acceleration that does not match the velocity they see, so the step
    recomputes the force at the end state. The recompute makes the next step start from the
    force at its actual start state, and a pure-drag run equal to Heun's method.
    '''
    dt, t_end = 0.1, 1.0
    pos0, vel0 = np.zeros((1, 3)), np.array([[1.0, 0.3, -0.2]])
    mass = np.ones(1)

    def test_reported_acc_matches_returned_state(self):
        drag, spring = _Drag(0.7), _CompositeConservative([_Spring(2.0)])
        result = Leapfrog().step(self.pos0, self.vel0, self.mass, 0.0, self.dt,
                                 NullSelfGravity(), spring, drag)
        np.testing.assert_array_equal(result.base_ext_acc,
                                      drag.acc(result.pos, result.vel, self.mass, result.t))

    def test_two_evaluations_per_step(self):
        drag = _CountingDrag(0.7)
        n_steps = round(self.t_end / self.dt)
        _end_state(self.dt, self.t_end, _CompositeConservative([]), drag, self.pos0, self.vel0)
        assert drag.calls == 2 * n_steps + 1

    def test_pure_drag_is_heun(self):
        # Heun (explicit trapezoid) for v' = f(v): v -> v + dt/2 (f(v) + f(v + dt f(v))).
        gamma = 0.7
        f = lambda v: -gamma * v
        v = self.vel0.copy()
        for _ in range(round(self.t_end / self.dt)):
            v = v + self.dt / 2 * (f(v) + f(v + self.dt * f(v)))
        _, v_code = _end_state(self.dt, self.t_end, _CompositeConservative([]), _Drag(gamma), self.pos0, self.vel0)
        np.testing.assert_allclose(v_code, v[0], rtol=1e-14)
