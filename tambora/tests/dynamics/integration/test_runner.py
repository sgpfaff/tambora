import warnings
from decimal import Decimal

import pytest
import numpy as np

from tambora.dynamics.integration import _runner, StepState
from galpy.util.coords import cyl_to_rect, cyl_to_rect_vec
from tambora.interop._galpy.bridge import _galpy_pot_to_acc_fn, _galpy_pot_to_pot_fn
from tambora.simulation import Sim
from tambora.dynamics import ExternalPotential, DirectSum, NullForce, NullSelfGravity
from tambora.dynamics.forces.CompositeForce import _CompositeConservative
from tambora.dynamics import Leapfrog
from tambora.dynamics.integration.integrate import _count_steps, _warn_uneven_end, _whole_steps
from galpy.potential import NFWPotential
from galpy.orbit import Orbit
import astropy.units as u

class TestOrbitIntegrationOutputShapes:
    @classmethod
    def setup_class(cls):
        from galpy.util.coords import rect_to_cyl, rect_to_cyl_vec
        t_end = 0.01 * u.Gyr
        dt = 5e-6 * u.Gyr
        integrator = Leapfrog()
        cls.t_end = t_end
        cls.ts = np.arange(0, t_end.value + dt.value, dt.value) * u.Gyr
        pot = NFWPotential(amp=1e13*u.Msun, a=20*u.kpc)
        pot.turn_physical_on()
        ext_force = _CompositeConservative([]) + ExternalPotential(pot)

        pos = np.array([[8., 0., 0.], [8., 0., 0.]])
        vel = np.array([[0.1, 220.0, 0.5], [0.2, 220.0, 0.5]])
        vel_internal = (vel * u.km/u.s).to(u.kpc/u.Gyr).value
        mass = np.array([1., 1.])
        (cls.pos_out, cls.vel_out, cls.ts_out,
        cls.self_acc_out, cls.self_pot_out)  = _runner(pos, vel_internal, mass, integrator, NullSelfGravity(), ext_force, NullForce(),
                                            0.0, t_end.value, dt.value, dt.value,
                                            return_self_gravity_pot=True, return_self_gravity_acc=True)

    def test_integrate_multiple_orbits_output_pos_shape(self):
        '''
        Test that the output positions have the correct shape when integrating multiple orbits.
        '''
        assert self.pos_out.shape == (len(self.ts_out), 2, 3)

    def test_integrate_multiple_orbits_output_vel_shape(self):
        '''
        Test that the output velocities have the correct shape when integrating multiple orbits.
        '''
        assert self.vel_out.shape == (len(self.ts_out), 2, 3)

    def test_integrate_multiple_orbits_output_self_acc_shape(self):
        '''
        Test that the output self-accelerations have the correct shape when integrating multiple orbits.
        '''
        assert self.self_acc_out.shape == (len(self.ts_out), 2, 3)

    def test_integrate_multiple_orbits_output_self_pot_shape(self):
        '''
        Test that the output self-potentials have the correct shape when integrating multiple orbits.
        '''
        assert self.self_pot_out.shape == (len(self.ts_out), 2)

# --- return option --------------------------------------------------------------------------------
class TestReturnOptions:
    @classmethod
    def setup_class(cls):
        t_end = 0.01 * u.Gyr
        dt = 5e-6 * u.Gyr
        integrator = Leapfrog()
        cls.t_end = t_end
        cls.dt = dt
        cls.ts = np.arange(0, t_end.value + dt.value, dt.value) * u.Gyr
        pot = NFWPotential(amp=1e13*u.Msun, a=20*u.kpc)
        pot.turn_physical_on()
        cls.integrator = integrator
        cls.self_gravity = DirectSum()
        cls.ext_force = _CompositeConservative([]) + ExternalPotential(pot)
        cls.pos = np.array([[8., 0., 0.], [8., 0., 0.]])
        vel = np.array([[0.1, 220.0, 0.5], [0.2, 220.0, 0.5]])
        cls.vel_internal = (vel * u.km/u.s).to(u.kpc/u.Gyr).value
        cls.mass = np.array([1., 1.])
    
    def test_return_self_potential_only(self):
        '''
        Test that we can return just the self-potential without the self-acceleration.
        '''
        out = _runner(self.pos, self.vel_internal, self.mass, self.integrator, self.self_gravity, self.ext_force, NullForce(), 
                      0.0, self.t_end.value, self.dt.value*10, self.dt.value*10,
                      return_self_gravity_pot=True, return_self_gravity_acc=False, eps=0.0)
        assert out[-1].shape == (len(out[2]), self.mass.shape[0])
        assert out[-2] is None

    def test_return_self_acceleration_only(self):
        '''
        Test that we can return just the self-acceleration without the self-potential.
        '''

        out = _runner(self.pos, self.vel_internal, self.mass, self.integrator, self.self_gravity, self.ext_force, NullForce(), 
                      0.0, self.t_end.value, self.dt.value*10, self.dt.value*10,
                                        return_self_gravity_pot=False, return_self_gravity_acc=True, eps=0.0)
        assert out[-2].shape == (len(out[2]), self.mass.shape[0], 3)
        assert out[-1] is None

    def test_return_self_acceleration_and_potential(self):
        '''
        Test that we can return both the self-acceleration and self-potential.
        '''
        out = _runner(self.pos, self.vel_internal, self.mass, self.integrator, self.self_gravity, self.ext_force, NullForce(), 
                      0.0, self.t_end.value, self.dt.value*10, self.dt.value*10,
                      return_self_gravity_pot=True, return_self_gravity_acc=True, eps=0.0)
        assert out[-2].shape == (len(out[2]), self.mass.shape[0], 3)
        assert out[-1].shape == (len(out[2]), self.mass.shape[0])

    def test_return_neither_self_acceleration_nor_potential(self):
        '''
        Test that we can return neither the self-acceleration nor self-potential.
        '''
        out = _runner(self.pos, self.vel_internal, self.mass, self.integrator, self.self_gravity, self.ext_force, NullForce(), 
                      0.0, self.t_end.value, self.dt.value*10, self.dt.value*10,
                      return_self_gravity_pot=False, return_self_gravity_acc=False, eps=0.0)
        assert out[-1] is None
        assert out[-2] is None

class TestTimeInputs:
    def test_forward_with_negative_dt_raises(self):
        # Forward span (t0 < t_end) requires a positive dt.
        with pytest.raises(ValueError, match="dt must be positive for forwards integration"):
            _runner(*[None]*7, t0=0.0,
                    t_end=1.0,
                    dt=-0.1,
                    dt_out=-0.1)

    def test_backward_with_positive_dt_raises(self):
        # Backward span (t0 > t_end) requires a negative dt.
        with pytest.raises(ValueError, match="dt must be negative for backwards integration"):
            _runner(*[None]*7, t0=1.0,
                    t_end=0.0,
                    dt=0.1,
                    dt_out=0.1)

    def test_dt_out_opposite_sign_to_dt_raises(self):
        # dt_out must share dt's sign (valid forward dt here, but a negative dt_out).
        with pytest.raises(ValueError, match="dt_out must have the same sign as dt"):
            _runner(*[None]*7, t0=0.0,
                    t_end=1.0,
                    dt=0.1,
                    dt_out=-0.1)

    def test_backward_integration_outputs_descending_times(self):
        # A consistent backward run (negative dt and dt_out) is accepted and
        # produces snapshot times running from t0 down to t_end.
        pos = np.zeros((1, 3))
        vel = np.zeros((1, 3))
        mass = np.ones(1)
        _, _, ts_out, _, _ = _runner(pos, vel, mass, Leapfrog(), NullSelfGravity(),
                _CompositeConservative([]), NullForce(), t0=0.0,
                t_end=-1.0,
                dt=-0.1,
                dt_out=-0.1)
        np.testing.assert_allclose(ts_out[0], 0.0)
        np.testing.assert_allclose(ts_out[-1], -1.0)
        assert ts_out.shape == (11,)

    def test_nonzero_t0_offsets_output_times(self):
        # t0 shifts the snapshot times: a run over [t0, t_end] starts at t0, ends at t_end.
        pos = np.zeros((1, 3))
        vel = np.zeros((1, 3))
        mass = np.ones(1)
        _, _, ts_out, _, _ = _runner(pos, vel, mass, Leapfrog(), NullSelfGravity(),
                _CompositeConservative([]), NullForce(), t0=1.0,
                t_end=2.0,
                dt=0.1,
                dt_out=0.1)
        np.testing.assert_allclose(ts_out[0], 1.0)
        np.testing.assert_allclose(ts_out[-1], 2.0)
        assert ts_out.shape == (11,)

    def test_dt_out_less_than_dt(self):
        with pytest.raises(ValueError, match="absolute value of dt_out must be greater than or equal to dt"):
            _runner(*[None]*7, t0=0.0,
                    t_end=1.0, 
                    dt=0.1, 
                    dt_out=0.05)
            
    def test_dt_out_not_a_multiple_of_dt_fails(self):
        with pytest.raises(ValueError, match="dt_out must be a multiple of dt."):
            _runner(*[None]*7, t0=0.0,
                    t_end=1.0, 
                    dt=0.1, 
                    dt_out=0.13)
            
    def test_dt_not_multiple_of_t_end_warns(self):
        t_end=1.0
        dt=0.13
        dt_out=0.13
        pos = np.zeros((1, 3))
        vel = np.zeros((1, 3))
        mass = np.ones(1)
        with pytest.warns(UserWarning, match="is not an exact multiple of dt=0.13 Gyr"):
            _, _, ts_out, _, _ = _runner(pos, vel, mass, Leapfrog(), NullSelfGravity(),
                    _CompositeConservative([]), NullForce(), t0=0.0,
                    t_end=t_end, 
                    dt=dt, 
                    dt_out=dt_out)
        np.testing.assert_equal(ts_out[-1], 0.91)

    def test_dt_out_not_multiple_of_t_end_warns(self):
        t_end=1.0
        dt=0.2
        dt_out=0.4
        pos = np.zeros((1, 3))
        vel = np.zeros((1, 3))
        mass = np.ones(1)
        with pytest.warns(UserWarning, match="Last output will be at t=0.8 Gyr instead of t=1.0 Gyr"):
            _, _, ts_out, _, _ = _runner(pos, vel, mass, Leapfrog(), NullSelfGravity(),
                    _CompositeConservative([]), NullForce(), t0=0.0,
                    t_end=t_end, 
                    dt=dt, 
                    dt_out=dt_out)
        np.testing.assert_equal(ts_out[-1], 0.8)
    
    def test_accepts_dt_out_equal_to_t_end(self):
        '''
        dt_out=0.075, dt=0.025 -> 3.0 in exact arithmetic, but
        0.075 and 0.025 are not exact in binary. The tolerant check
        should accept this.
        '''
        t_end=0.1
        dt=0.005
        dt_out=0.1
        pos = np.zeros((1, 3))
        vel = np.zeros((1, 3))
        mass = np.ones(1)
        _runner(pos, vel, mass, Leapfrog(), NullSelfGravity(),
                    _CompositeConservative([]), NullForce(), t0=0.0,
                    t_end=t_end, 
                    dt=dt, 
                    dt_out=dt_out)
        
    def test_accepts_dt_equal_to_t_end(self):
        '''
        dt_out=0.075, dt=0.025 -> 3.0 in exact arithmetic, but
        0.075 and 0.025 are not exact in binary. The tolerant check
        should accept this.
        '''
        t_end=0.1
        dt=0.1
        dt_out=0.1
        pos = np.zeros((1, 3))
        vel = np.zeros((1, 3))
        mass = np.ones(1)
        _runner(pos, vel, mass, Leapfrog(), NullSelfGravity(),
                    _CompositeConservative([]), NullForce(), t0=0.0,
                    t_end=t_end, 
                    dt=dt, 
                    dt_out=dt_out)
    
    def test_float_tolerant_dt_out_dt_accepts_exact_multiples(self):
        '''
        dt_out=0.1, dt=0.001 -> ratio = 100 exactly.
        Should not raise despite floating-point representation.
        '''
        t_end=1.0
        dt=0.001
        dt_out=0.01
        pos = np.zeros((1, 3))
        vel = np.zeros((1, 3))
        mass = np.ones(1)
        _runner(pos, vel, mass, Leapfrog(), NullSelfGravity(),
                    _CompositeConservative([]), NullForce(), t0=0.0,
                    t_end=t_end, 
                    dt=dt, 
                    dt_out=dt_out)


    def test_float_tolerant_dt_out_dt_accepts_tricky_floats(self):
        '''
        dt_out=0.075, dt=0.025 -> 3.0 in exact arithmetic, but
        0.075 and 0.025 are not exact in binary. The tolerant check
        should accept this.
        '''
        t_end=0.1
        dt=0.025
        dt_out=0.075
        pos = np.zeros((1, 3))
        vel = np.zeros((1, 3))
        mass = np.ones(1)
        _runner(pos, vel, mass, Leapfrog(), NullSelfGravity(),
                    _CompositeConservative([]), NullForce(), t0=0.0,
                    t_end=t_end, 
                    dt=dt, 
                    dt_out=dt_out)

    def test_float_tolerant_dt_out_dt_rejects_genuine_nonmultiple(self):
        '''
        dt_out=0.07, dt=0.03 -> ratio approx 2.333, genuinely not an integer.
        Should raise ValueError.
        '''
        t_end=1.0
        dt=0.03
        dt_out=0.07
        pos = np.zeros((1, 3))
        vel = np.zeros((1, 3))
        mass = np.ones(1)
        with pytest.raises(ValueError, match="dt_out must be a multiple of dt."):
            _runner(pos, vel, mass, Leapfrog(), NullSelfGravity(),
                        _CompositeConservative([]), NullForce(), t0=0.0,
                        t_end=t_end, 
                        dt=dt, 
                        dt_out=dt_out)

    def test_exact_multiples_no_warnings(self):
        '''
        dt_out and t_end are exact multiples of dt.
        No UserWarning should be raised.
        '''
        t_end=1.0
        dt=0.1
        dt_out=0.1
        pos = np.zeros((1, 3))
        vel = np.zeros((1, 3))
        mass = np.ones(1)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            _runner(pos, vel, mass, Leapfrog(), NullSelfGravity(),
                        _CompositeConservative([]), NullForce(), t0=0.0,
                        t_end=t_end, 
                        dt=dt, 
                        dt_out=dt_out)

class TestTimeStepInputs:
    @classmethod
    def setup_class(cls):
        t_end = 0.01 * u.Gyr
        dt = 5e-6 * u.Gyr
        cls.integrator = Leapfrog()
        cls.t_end = t_end
        cls.ts = np.arange(0, t_end.value + dt.value, dt.value) * u.Gyr
        pot = NFWPotential(amp=1e13*u.Msun, a=20*u.kpc)
        pot.turn_physical_on()
        R, vR, vT, z, vz, phi = 8., 0.1, 220.0, 0., 0.5, 0.
        cls.pos = np.array([cyl_to_rect(R, phi, z)])
        cls.vel = np.array([(cyl_to_rect_vec(vR, vT, vz, phi) * u.km/u.s).to(u.kpc/u.Gyr).value])
        cls.ext_force = _CompositeConservative([]) + ExternalPotential(pot)
        
    def test_output_shape_for_dt_out_multiple_of_dt(self, t_end=0.1, dt=0.01, dt_out=0.02):
        '''
        Test that the output arrays have the correct shape when dt_out is a multiple of dt.
        '''
        pos_out, vel_out, ts_out, _, _ = _runner(self.pos, self.vel, np.array([1.]), self.integrator, NullSelfGravity(), self.ext_force, NullForce(),
                                            0.0, t_end, dt, dt_out,
                                            return_self_gravity_pot=False, return_self_gravity_acc=False)
        expected_num_outputs = int(t_end / dt_out) + 1
        assert ts_out.shape == (expected_num_outputs,)
        assert pos_out.shape == (expected_num_outputs, 1, 3)
        assert vel_out.shape == (expected_num_outputs, 1, 3)
    
    def test_output_shape_for_dt_not_multiple_of_t_end(self, t_end=0.1, dt=0.011, dt_out=0.022):
        '''
        Test that the output arrays have the correct shape when dt_out is not a multiple of dt.
        '''
        pos_out, vel_out, ts_out, _, _ = _runner(self.pos, self.vel, np.array([1.]), self.integrator, NullSelfGravity(), self.ext_force, NullForce(),
                                            0.0, t_end, dt, dt_out,
                                            return_self_gravity_pot=False, return_self_gravity_acc=False)
        expected_num_outputs = int(t_end / dt_out) + 1
        assert ts_out.shape == (expected_num_outputs,)
        assert pos_out.shape == (expected_num_outputs, 1, 3)
        assert vel_out.shape == (expected_num_outputs, 1, 3)


    def test_output_shape_for_dt_out_not_multiple_of_t_end(self, t_end=0.1, dt=0.01, dt_out=0.03):
        '''
        Test that the output arrays have the correct shape when dt_out is not a multiple of dt.
        '''
        pos_out, vel_out, ts_out, _, _ = _runner(self.pos, self.vel, np.array([1.]), self.integrator, NullSelfGravity(), self.ext_force, NullForce(),
                                            0.0, t_end, dt, dt_out,
                                            return_self_gravity_pot=False, return_self_gravity_acc=False)
        expected_num_outputs = int(t_end / dt_out) + 1
        assert ts_out.shape == (expected_num_outputs,)
        assert pos_out.shape == (expected_num_outputs, 1, 3)
        assert vel_out.shape == (expected_num_outputs, 1, 3)

# --- time-dependent external potential --------------------------------------------------------- #

from galpy.potential import DehnenSmoothWrapperPotential
from tambora.units import KMS_TO_KPCGYR

def test_time_dependent_potential_matches_galpy():
    '''
    Integrate an orbit in a DehnenSmoothWrapperPotential (NFW that grows from
    zero to full strength) and compare the result against galpy's own orbit
    integration.  This verifies that the integration time is correctly
    forwarded to external force functions.
    '''
    # Static NFW wrapped in a smooth growth envelope.
    nfw_td = NFWPotential(amp=1e13 * u.Msun, a=20 * u.kpc)
    smooth_pot = DehnenSmoothWrapperPotential(pot=nfw_td, tform=0., tsteady=0.02*u.Gyr)
    smooth_pot.turn_physical_on()

    # Integration parameters
    td_t_end = 0.01 * u.Gyr
    td_dt = 5e-6 * u.Gyr
    td_ts = np.arange(0, td_t_end.value + td_dt.value, td_dt.value) * u.Gyr

    # Initial conditions: particle at R=8 kpc with some velocity
    td_R, td_vR, td_vT, td_z, td_vz, td_phi = 8., 0.1, 220.0, 0., 0.5, 0.
    td_pos = np.array([cyl_to_rect(td_R, td_phi, td_z)])
    td_vel = np.array([(cyl_to_rect_vec(td_vR, td_vT, td_vz, td_phi) * u.km / u.s).to(u.kpc / u.Gyr).value])

    integrator = Leapfrog()
    # tambora integration
    td_force = _CompositeConservative([]) + ExternalPotential(smooth_pot)
    td_pos_out, td_vel_out, td_ts_out, _, _ = _runner(
        td_pos, td_vel, np.array([1.0]),
        integrator, NullSelfGravity(), td_force, NullForce(),
        0.0, td_t_end.value, td_dt.value, td_dt.value, 
        return_self_gravity_pot=False, return_self_gravity_acc=False,
    )

    # galpy reference integration
    td_o = Orbit([td_R * u.kpc, td_vR * u.km / u.s, td_vT * u.km / u.s,
                  td_z * u.kpc, td_vz * u.km / u.s, td_phi * u.rad])
    td_o.integrate(td_ts, smooth_pot, method='leapfrog_c', dt=td_dt)
    td_o.turn_physical_on()

    np.testing.assert_allclose(
        td_pos_out[..., 0].squeeze(), td_o.x(td_ts, use_physical=True, quantity=False).T.squeeze(),
        rtol=1e-8,
        err_msg="x position does not match galpy for time-dependent potential.",
    )
    np.testing.assert_allclose(
        td_pos_out[..., 1].squeeze(), td_o.y(td_ts, use_physical=True, quantity=False).T.squeeze(),
        rtol=1e-6,
        err_msg="y position does not match galpy for time-dependent potential.",
    )
    np.testing.assert_allclose(
        td_pos_out[..., 2].squeeze(), td_o.z(td_ts, use_physical=True, quantity=False).T.squeeze(),
        rtol=1e-6,
        err_msg="z position does not match galpy for time-dependent potential.",
    )

def test_time_dependent_potential_differs_from_static():
    '''
    Verify that a time-dependent potential actually produces different
    trajectories than a static one.  This catches the case where t=0 is
    silently passed — the growing potential at t=0 has zero force, so the
    particle would drift in a straight line.
    '''
    nfw_static = NFWPotential(amp=1e13 * u.Msun, a=20 * u.kpc)
    nfw_growing = DehnenSmoothWrapperPotential(pot=nfw_static, tform=0., tsteady=0.02*u.Gyr)
    nfw_growing.turn_physical_on()
    nfw_growing_force = _CompositeConservative([]) + ExternalPotential(nfw_growing)

    td2_t_end = 0.01 * u.Gyr
    td2_dt = 5e-6 * u.Gyr

    td2_R, td2_phi, td2_z = 8., 0., 0.
    td2_vR, td2_vT, td2_vz = 0.1, 220.0, 0.5
    td2_pos = np.array([cyl_to_rect(td2_R, td2_phi, td2_z)])
    td2_vel = np.array([(cyl_to_rect_vec(td2_vR, td2_vT, td2_vz, td2_phi) * u.km / u.s).to(u.kpc / u.Gyr).value])

    integrator = Leapfrog()

    # Integrate in growing potential
    #acc_growing = _galpy_pot_to_acc_fn(nfw_growing)
    pos_growing, _, _, _, _ = _runner(
        td2_pos.copy(), td2_vel.copy(), np.array([1.0]),
        integrator, NullSelfGravity(), nfw_growing_force, NullForce(),
        0.0, td2_t_end.value, td2_dt.value, td2_dt.value,
        return_self_gravity_pot=False, return_self_gravity_acc=False,
    )

    # Integrate in static potential
    nfw_static.turn_physical_on()
    # acc_static = _galpy_pot_to_acc_fn(nfw_static)
    static_ext_force = _CompositeConservative([]) + ExternalPotential(nfw_static)
    pos_static, _, _, _, _ = _runner(
        td2_pos.copy(), td2_vel.copy(), np.array([1.0]),
        integrator, NullSelfGravity(), static_ext_force, NullForce(),
        0.0, td2_t_end.value, td2_dt.value, td2_dt.value,
        return_self_gravity_pot=False, return_self_gravity_acc=False,
    )

    # Trajectories must differ (growing starts weaker)
    final_diff = np.linalg.norm(pos_growing[-1] - pos_static[-1])
    assert final_diff > 1e-6, (
        f"Growing and static potentials produced the same trajectory (diff={final_diff}). "
        "Time is likely not being forwarded to the external force function."
    )

from tambora.interop._galpy.bridge import _galpy_pot_to_pot_fn

def test_time_dependent_potential_energy_matches_galpy():
    '''
    Compare the total energy trajectory E(t) = KE + PE from tambora
    against galpy for a time-dependent potential.

    In a time-dependent potential total energy is NOT conserved — it
    changes as dE/dt = dPhi/dt.  The correct check is that both
    integrators agree on the energy trajectory, confirming that the
    time argument is threaded correctly through the force evaluation.
    '''
    nfw_e = NFWPotential(amp=1e13 * u.Msun, a=20 * u.kpc)
    smooth_e = DehnenSmoothWrapperPotential(pot=nfw_e, tform=0., tsteady=2. * u.Gyr)
    smooth_e.turn_physical_on()

    # Short enough integration with fine timestep for close agreement
    e_t_end = 0.1 * u.Gyr
    e_dt = 1e-3 * u.Gyr
    e_dt_out = e_dt
    e_ts = np.arange(0, e_t_end.value + e_dt.value, e_dt.value) * u.Gyr

    e_R, e_vR, e_vT, e_z, e_vz, e_phi = 8., 0.1, 220.0, 0., 0.5, 0.
    e_pos = np.array([cyl_to_rect(e_R, e_phi, e_z)])
    e_vel = np.array([(cyl_to_rect_vec(e_vR, e_vT, e_vz, e_phi)
                       * u.km / u.s).to(u.kpc / u.Gyr).value])

    # --- tambora integration ---
    integrator = Leapfrog()
    ext_force = _CompositeConservative([]) + ExternalPotential(smooth_e)
    e_pos_out, e_vel_out, e_ts_out, _, _ = _runner(
        e_pos, e_vel, np.array([1.0]),
        integrator, NullSelfGravity(), ext_force, NullForce(),
        0.0, e_t_end.value, e_dt.value, e_dt_out.value, return_self_gravity_pot=False, return_self_gravity_acc=False,
    )
    nsnaps, npart = e_pos_out.shape[:2]
    ez_KE = 0.5 * np.sum(e_vel_out ** 2, axis=-1).squeeze()         # (nsnaps,)
    # galpy's DehnenSmoothWrapperPotential._smooth uses scalar comparison on t,
    # so we must evaluate the potential one snapshot at a time.
    ez_PE = np.array([
        ext_force.potential(e_pos_out[i], np.ones(npart), t=e_ts_out[i])
        for i in range(nsnaps)
    ]).squeeze()
    ez_E = ((ez_KE + ez_PE) * u.kpc ** 2 / u.Gyr ** 2).to(u.km ** 2 / u.s ** 2).value

    # --- galpy reference ---
    e_o = Orbit([e_R * u.kpc, e_vR * u.km / u.s, e_vT * u.km / u.s,
                 e_z * u.kpc, e_vz * u.km / u.s, e_phi * u.rad])
    e_o.integrate(e_ts, smooth_e, method='leapfrog_c', dt=e_dt)
    e_o.turn_physical_on()
    galpy_E = e_o.E(e_ts, pot=smooth_e, quantity=True).to(u.km ** 2 / u.s ** 2).value

    # Energy trajectories should agree closely
    np.testing.assert_allclose(
        ez_E, galpy_E, rtol=1e-6,
        err_msg="Energy trajectory does not match galpy for time-dependent potential.",
    )

    # Sanity: energy should NOT be constant (since potential is time-dependent)
    energy_range = np.ptp(ez_E)
    assert energy_range > 1.0, (
        f"Energy barely changed (range={energy_range:.2e} km^2/s^2) — "
        "time-dependent potential may not be evolving."
    )


# --- hooks fire end-to-end through Sim.add_hook / run ------------------------- #

def test_a_hook_fires_during_run_with_step_state():
    '''A hook registered via add_hook is invoked each output during the run,
    receiving a live StepState.

    Exercises the full documented path Sim.add_hook -> run -> _fire -> hook(state),
    and confirms the argument is a real StepState view (its accessors work and
    carry the component's shape). The StepState object is reused across fires,
    so per-fire data must be copied out inside the hook rather than by stashing
    the state itself.
    '''
    seen_t, seen_shapes, seen_is_state = [], [], []

    class _Record(Hook):
        def __call__(self, state):
            seen_t.append(state.t)
            seen_shapes.append(state.pos().shape)
            seen_is_state.append(isinstance(state, StepState))

    sim = Sim(solver=None)
    sim.add_particles(np.zeros((4, 3)), np.zeros((4, 3)), np.ones(4), name='c')
    sim.add_hook(_Record(every=1))

    sim.run(t_end=1.0, dt=0.5, dt_out=0.5, progress=False)

    # Fires once at t0 then at every output (dt_out == dt here): t = 0.0, 0.5, 1.0.
    np.testing.assert_allclose(seen_t, [0.0, 0.5, 1.0])
    assert all(seen_is_state)                    # really a StepState, not a raw tuple
    assert seen_shapes == [(4, 3), (4, 3), (4, 3)]   # component's live positions



# --- times come from the step count, so every part of a run agrees on them ------ #

from tambora.dynamics.forces.external_force import ExternalConservativeForce as _ExtCons
from tambora.dynamics.hooks import BoundednessHook, Hook


class _TimeRecordingField(_ExtCons):
    """A zero field that records each time it is evaluated at."""
    def __init__(self):
        self.times = []

    def acc(self, pos, t):
        self.times.append(t)
        return np.zeros_like(pos)

    def potential(self, pos, t):
        return np.zeros(len(pos))


class _Times(Hook):
    """Records the time of each fire."""
    def __init__(self, every):
        super().__init__(every=every)
        self.t = []

    def __call__(self, state):
        self.t.append(state.t)


def _run_recording_times(t0, t_end, dt, dt_out, every=None):
    """Run one particle; return the snapshot times, the times hooks saw, and the times forces saw.

    The hook fires every *every* steps, or at each output if *every* is None.
    """
    every = _count_steps(dt, dt_out, t0, t_end)[2] if every is None else every
    hook, field = _Times(every=every), _TimeRecordingField()
    _, _, ts_out, _, _ = _runner(np.zeros((1, 3)), np.zeros((1, 3)), np.ones(1), Leapfrog(),
                                 NullSelfGravity(), _CompositeConservative([field]), NullForce(),
                                 t0=t0, t_end=t_end, dt=dt, dt_out=dt_out, progress=False,
                                 hooks=[hook])
    return ts_out, np.array(hook.t), np.array(field.times)


class TestStepClock:
    # dt = 1e-3 is a case where summing dt drifts: the 10th sum is 0.010000000000000002, not 0.01.
    t0, t_end, dt, dt_out = 0.3, 1.3, 1e-3, 1e-2

    def test_summing_dt_would_drift_here(self):
        # Guards the tests below: with these settings, t + dt + ... differs from t0 + n dt.
        t, drifted = self.t0, False
        for n in range(1, 1001):
            t += self.dt
            drifted |= t != self.t0 + n * self.dt
        assert drifted

    def test_hooks_at_outputs_see_the_snapshot_times_exactly(self):
        ts_out, seen, _ = _run_recording_times(self.t0, self.t_end, self.dt, self.dt_out)
        np.testing.assert_array_equal(seen, ts_out)

    def test_hooks_see_t0_plus_step_times_dt_at_every_step(self):
        _, seen, _ = _run_recording_times(self.t0, self.t_end, self.dt, self.dt_out, every=1)
        np.testing.assert_array_equal(seen, self.t0 + np.arange(len(seen)) * self.dt)

    def test_forces_are_evaluated_at_exactly_the_step_times(self):
        _, _, forced = _run_recording_times(self.t0, self.t_end, self.dt, self.dt_out, every=1)
        assert set(forced) == set(self.t0 + np.arange(1001) * self.dt)

    def test_backward_runs_count_steps_too(self):
        ts_out, seen, _ = _run_recording_times(0.0, -1.0, -self.dt, -self.dt_out)
        np.testing.assert_array_equal(seen, ts_out)
        np.testing.assert_array_equal(ts_out, np.arange(len(ts_out)) * 10 * -self.dt)

    def test_boundedness_transitions_are_found_at_the_snapshot_times(self, monkeypatch):
        # A particle unbinding at an output must show up in mask_at(sim.times[k]) for that output.
        flip_step = 30

        def scripted(state, component=None, **kw):
            mask = np.ones(3, dtype=bool)
            mask[0] = state.step < flip_step
            return mask

        monkeypatch.setattr(StepState, 'bound_mask', scripted)
        sim = Sim(solver=None)
        sim.add_particles(np.zeros((3, 3)), np.zeros((3, 3)), np.ones(3), name='c')
        bh = BoundednessHook('c', eps=0.01, every=round(self.dt_out / self.dt))
        sim.add_hook(bh)
        sim.run(t_end=0.1, dt=self.dt, dt_out=self.dt_out, progress=False, monitors=False)

        k = flip_step // round(self.dt_out / self.dt)
        assert bh.mask_at(sim.times[k - 1])[0]
        assert not bh.mask_at(sim.times[k])[0]

    def test_monitor_times_match_the_snapshot_times(self):
        sim = Sim(solver=None)
        sim.add_particles(np.zeros((2, 3)), np.ones((2, 3)), np.ones(2), name='c')
        sim.run(t_end=1.0, dt=self.dt, dt_out=self.dt_out, progress=False)
        np.testing.assert_array_equal(sim.monitor.t, sim.times)


# --- the runner hands each output to a recorder ---------------------------------- #

from tambora.dynamics.integration.recorder import _Recorder, _MemoryRecorder


class _LoggingRecorder(_MemoryRecorder):
    """A memory recorder that also logs what the runner asks of it."""
    def __init__(self):
        self.calls = []

    def begin(self, nsnaps, n_particles, keep_acc, keep_pot):
        self.calls.append(('begin', nsnaps, n_particles, keep_acc, keep_pot))
        super().begin(nsnaps, n_particles, keep_acc, keep_pot)

    def record(self, step, t, pos, vel, self_acc, self_pot):
        self.calls.append(('record', step, t))
        super().record(step, t, pos, vel, self_acc, self_pot)


def test_runner_hands_each_output_to_the_recorder():
    rec = _LoggingRecorder()
    out = _runner(np.zeros((2, 3)), np.ones((2, 3)), np.ones(2), Leapfrog(), DirectSum(),
                  _CompositeConservative([]), NullForce(), t0=0.0, t_end=1.0, dt=0.1, dt_out=0.2,
                  return_self_gravity_pot=False, progress=False, eps=0.1, recorder=rec)
    assert rec.calls[0] == ('begin', 6, 2, True, False)
    assert [c[1] for c in rec.calls[1:]] == [0, 2, 4, 6, 8, 10]
    assert all(c[0] == 'record' for c in rec.calls[1:])
    for got, want in zip(out, rec.outputs()):
        assert got is want or (got is None and want is None) or np.shares_memory(got, want)


def test_a_recorder_must_implement_the_interface():
    class Incomplete(_Recorder):
        def begin(self, nsnaps, n_particles, keep_acc, keep_pot): pass

    with pytest.raises(TypeError):
        Incomplete()


# --- the number of outputs is the number the run actually reaches ----------------- #

@pytest.mark.filterwarnings("ignore:Simulation duration")
class TestOutputCount:
    def test_no_phantom_output_when_t_end_falls_just_short(self):
        # (t_end - t0)/dt_out rounds to 2, but only 19 steps fit: one output after t0.
        ts_out, seen, _ = _run_recording_times(0.0, 0.019999999999, 1e-3, 1e-2)
        np.testing.assert_array_equal(ts_out, [0.0, 0.01])
        np.testing.assert_array_equal(seen, ts_out)

    def test_last_output_is_kept_when_dt_out_is_a_hair_over_a_multiple(self):
        # (t_end - t0)/dt_out rounds down to 299, but 3000 steps make 300 outputs after t0.
        ts_out, seen, _ = _run_recording_times(0.0, 3.0, 1e-3, 0.0100000000001)
        assert len(ts_out) == 301
        assert ts_out[-1] == 3.0
        np.testing.assert_array_equal(seen, ts_out)

    @pytest.mark.parametrize("t_end, dt, dt_out", [(1.0, 0.1, 0.2), (1.0, 0.13, 0.13), (1.0, 0.2, 0.4),
                                                   (0.5, 0.1, 0.1), (-1.0, -0.1, -0.3)])
    def test_outputs_are_exactly_where_output_hooks_fire(self, t_end, dt, dt_out):
        ts_out, seen, _ = _run_recording_times(0.0, t_end, dt, dt_out)
        np.testing.assert_array_equal(seen, ts_out)


# --- a warning when, and only when, the last step or the last output comes before t_end --- #

def _warnings_and_ends(t0, t_end, dt, dt_out):
    """A run's warnings, the time of its last output and the time of its last step."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        ts_out, _, force_ts = _run_recording_times(t0, t_end, dt, dt_out)
    return [str(w.message) for w in caught], ts_out[-1], force_ts[-1]


class TestUnevenEndWarnings:
    @pytest.mark.parametrize("t0, t_end, dt, dt_out", [
        (0.0, 1.0, 0.1, 0.2),
        (0.0, 3.0, 1e-3, 0.0100000000001),     # dt_out a hair over a multiple of dt
        (0.0, 3.0, 1e-3, 0.0099999999999),     # ... and a hair under
        (0.0, 3.0 + 1e-13, 1e-3, 1e-2),        # t_end a hair past a whole number of steps
        (0.3, 1.3, 1e-3, 1e-2),
        (0.0, -1.0, -0.1, -0.2),
        (4.2, 4.201, 5e-7, 5e-5),              # a tiny dt late in time (see TestTinyStepsLateInTime):
        (4.1, 4.099, -5e-7, -5e-5),            # a fixed 1e-9 tolerance lost the last step and output here,
        (8.1, 8.101, 1e-6, 1e-4),              # and raised false alarms here
        (8.3, 8.299, -1e-6, -1e-4),
    ])
    def test_no_warning_when_the_last_output_is_at_t_end(self, t0, t_end, dt, dt_out):
        messages, last_output, _ = _warnings_and_ends(t0, t_end, dt, dt_out)
        assert messages == []
        assert last_output == pytest.approx(t_end, abs=1e-12)

    @pytest.mark.parametrize("t0, t_end, dt, dt_out, steps_fall_short", [
        (0.0, 1.0, 0.1, 0.3, False),           # the last output at 0.9; the run goes on to 1.0
        (0.0, 1.0, 0.2, 0.4, False),
        (0.0, -1.0, -0.1, -0.3, False),
        (0.0, 1.05, 0.1, 0.5, True),           # the run and its last output end at 1.0
        (0.0, 1.0, 0.13, 0.13, True),
        (0.0, 1.0, 0.13, 0.1300000001, True),  # the time comes from the steps, not from dt_out
        (0.0, 0.019999999999, 1e-3, 1e-2, True),
        (0.3, 1.3, 0.1, 0.3, False),
        (0.3, 1.35, 0.1, 0.5, True),
        (1.0, 0.0, -0.1, -0.3, False),
        (8.1, 8.1010005, 1e-6, 1e-4, True),    # half a step over, late in time: still cut
        (8.1, 8.1010000000001, 1e-6, 1e-4, True),  # ... and 1e-7 of a step over
    ])
    def test_each_warning_gives_the_time_the_run_actually_reaches(self, t0, t_end, dt, dt_out,
                                                                  steps_fall_short):
        messages, last_output, last_step = _warnings_and_ends(t0, t_end, dt, dt_out)
        expected = [f"multiple of dt={dt} Gyr. The run will end at t={last_step:.10g} Gyr "
                    f"instead of t={t_end} Gyr."] if steps_fall_short else []
        expected.append(f"multiple of dt_out={dt_out} Gyr. Last output will be at t={last_output:.10g} Gyr "
                        f"instead of t={t_end} Gyr.")
        assert len(messages) == len(expected)
        for message, end in zip(messages, expected):
            assert message.startswith(f"Simulation duration ({t_end - t0} Gyr) is not an exact "), message
            assert message.endswith(end), message


# --- a tiny dt late in time: round-off in t_end - t0 is more than 1e-9 of a step --- #

def _decimal_runs():
    """(t0, t_end, dt, steps) of runs typed as decimals, forward and backward, t0 within 13.8 Gyr."""
    for t0 in (Decimal(i) / 10 for i in range(-138, 139)):
        for duration in (Decimal('0.01'), Decimal('0.05'), Decimal('0.35'), Decimal('7.3')):
            for dt in (Decimal('1e-6'), Decimal('2e-7')):
                for sign in (1, -1):
                    yield float(t0), float(t0 + sign * duration), sign * float(dt), int(duration / dt)
    for t_end in (Decimal('8.8'), Decimal('10.3'), Decimal('13.8')):     # long runs from 0
        yield 0.0, float(t_end), 1e-6, int(t_end / Decimal('1e-6'))


class TestTinyStepsLateInTime:
    def test_a_whole_number_of_steps_late_in_time_is_counted_whole(self):
        # The ratio is off by up to ~4 ulp(t)/dt: here more than a fixed 1e-9 of a step.
        t0, t_end, dt = 8.3, 8.35, 1e-6
        assert abs((t_end - t0) / dt - 50000) > 1e-9
        assert _whole_steps(dt, t0, t_end) == (50000, True)
        assert _count_steps(dt, 1e-4, t0, t_end)[:2] == (50000, 501)

    def test_whole_steps_are_counted_whole_and_not_warned_about(self):
        wrong = []
        for t0, t_end, dt, steps in _decimal_runs():
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                _warn_uneven_end(dt, 100 * dt, t0, t_end)
            n_steps = _count_steps(dt, 100 * dt, t0, t_end)[0]
            if n_steps != steps or caught:
                wrong.append((t0, t_end, dt, n_steps - steps, len(caught)))
        assert wrong == []


def test_each_output_is_recorded_after_the_hooks_due_at_its_step():
    log = []

    class OrderRecorder(_MemoryRecorder):
        def record(self, step, t, pos, vel, self_acc, self_pot):
            log.append(('record', step))
            super().record(step, t, pos, vel, self_acc, self_pot)

    class LogHook(Hook):
        def __call__(self, state):
            log.append(('hook', state.step))

    _runner(np.zeros((1, 3)), np.ones((1, 3)), np.ones(1), Leapfrog(), NullSelfGravity(),
            _CompositeConservative([]), NullForce(), t0=0.0, t_end=1.0, dt=0.1, dt_out=0.2, progress=False,
            hooks=[LogHook(every=2)], recorder=OrderRecorder())
    assert log == [(kind, step) for step in (0, 2, 4, 6, 8, 10) for kind in ('hook', 'record')]
