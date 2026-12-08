"""Sim.from_snapshot: a new Sim that starts from one of another Sim's outputs."""
import numpy as np
import pytest
from galpy import potential as gp

import tambora.simulation.simulation as simulation_module
from tambora.dynamics import DirectSum, FalcON, NullSelfGravity
from tambora.io.run_files import read_run
from tambora.simulation import Sim
from tambora.tests.io.test_saved_forces import NOT_SAVED, _ramp
from tambora.tests.io.test_streaming_sim import RUN, _Drag, _Note, _sim


def _nfw():
    return gp.NFWPotential(a=2., normalize=0.35, ro=8., vo=220.)


def _ran(**kwargs):
    sim = _sim(**kwargs)
    sim.add_force(_nfw())
    sim.run(**RUN)
    return sim


def _forces(sim):
    return sim._conserv_ext_force.members + sim._base_ext_force.members


# --- what the new Sim gets ------------------------------------------------------------ #

@pytest.mark.parametrize("pick", [dict(t=0.1), dict(index=2), dict(index=-1)], ids=['t', 'index', 'last'])
def test_the_new_sim_starts_from_the_particles_at_that_output(pick):
    sim = _ran()
    new = Sim.from_snapshot(sim, **pick)
    t = sim.times[sim._ti(**pick)]
    np.testing.assert_array_equal(new.times, [t])
    assert new._slices == sim._slices
    for name in ('a', 'b'):
        old, now = getattr(sim, name), getattr(new, name)
        np.testing.assert_array_equal(now.pos(t=t), old.pos(t=t))
        np.testing.assert_array_equal(now.vel(t=t), old.vel(t=t))
        np.testing.assert_array_equal(now.mass, old.mass)
        np.testing.assert_array_equal(now.eps(), old.eps())


def test_the_new_sims_arrays_are_its_own():
    sim = _ran()
    pos, mass, eps = sim.pos(index=-1).copy(), sim.mass.copy(), sim.eps().copy()
    new = Sim.from_snapshot(sim, index=-1)
    new._init_pos[:] = new._mass[:] = new._eps[:] = 0.
    np.testing.assert_array_equal(sim.pos(index=-1), pos)
    np.testing.assert_array_equal(sim.mass, mass)
    np.testing.assert_array_equal(sim.eps(), eps)


def test_the_new_sim_hasnt_run_and_takes_particles_forces_and_hooks():
    new = Sim.from_snapshot(_ran(), t=0.1)
    assert not new._has_run and new.hooks == () and new.monitor is None
    new.add_particles(np.ones((1, 3)), np.zeros((1, 3)), np.ones(1), name='c', eps=0.1)
    new.add_force(_Drag())
    new.add_hook(_Note(every=1))
    new.run(**{**RUN, 't_end': 0.2})
    np.testing.assert_allclose(new.times, [0.1, 0.15, 0.2])


def test_running_on_from_an_output_matches_the_run_that_went_on():
    sim = _ran()
    new = Sim.from_snapshot(sim, t=0.1)
    new.run(**{**RUN, 't_end': 0.2})
    np.testing.assert_allclose(new.times, sim.times[2:], rtol=1e-15)
    np.testing.assert_array_equal(new.pos(), sim.pos()[2:])
    np.testing.assert_array_equal(new.vel(), sim.vel()[2:])


def test_the_forces_are_the_same_objects_and_keep_save_with_run(tmp_path):
    def add(sim):
        sim.add_force(nfw)
        sim.add_force(drag)
        sim.add_force(disc, save_with_run=False)
        sim.add_force(ramp)

    nfw, drag, ramp = _nfw(), _Drag(), _ramp()
    disc = gp.TimeDependentAmplitudeWrapperPotential(A=lambda t: 1., pot=gp.MiyamotoNagaiPotential(ro=8., vo=220.))
    sim, ref = _sim(), _sim(t0=0.1, output_dir=tmp_path / 'ref')
    add(sim)
    sim.run(**RUN)
    with pytest.warns(UserWarning, match=NOT_SAVED):
        add(ref)
    with pytest.warns(UserWarning, match=NOT_SAVED) as caught:      # the ramp's, not the disc's
        new = Sim.from_snapshot(sim, t=0.1, output_dir=tmp_path / 'new')
    assert len(caught) == 1 and caught[0].filename == __file__
    assert all(a is b for a, b in zip(_forces(new), _forces(sim))) and len(_forces(new)) == 4
    for each in (new, ref):
        each.run(**{**RUN, 't_end': 0.2})
    assert read_run(tmp_path / 'new')['forces'] == read_run(tmp_path / 'ref')['forces']


def test_hooks_arent_copied_and_the_old_sim_stays_as_it_was():
    sim = _sim()
    note = _Note(every=1)
    sim.add_hook(note)
    sim.run(**RUN)
    drift, pos = sim.monitor.drift['energy'].copy(), sim.pos().copy()
    new = Sim.from_snapshot(sim, t=0.1)
    assert new.hooks == ()
    new.run(**{**RUN, 't_end': 0.3})
    assert new.monitor is not sim.monitor and sim.hooks == (note, sim.monitor)
    np.testing.assert_array_equal(sim.monitor.drift['energy'], drift)
    np.testing.assert_array_equal(sim.pos(), pos)


def test_the_solver_is_the_sims_unless_given():
    sim = _ran()
    assert Sim.from_snapshot(sim, index=-1)._self_gravity_force is sim._self_gravity_force
    given = FalcON()
    assert Sim.from_snapshot(sim, index=-1, solver=given)._self_gravity_force is given
    assert isinstance(Sim.from_snapshot(sim, index=-1, solver=None)._self_gravity_force, NullSelfGravity)


def test_particles_without_softening_need_a_new_sim_without_self_gravity():
    sim = Sim(solver=None)
    sim.add_particles(np.ones((2, 3)), np.zeros((2, 3)), np.ones(2), name='a')
    sim.run(**RUN, monitors=False)
    assert isinstance(Sim.from_snapshot(sim, index=-1)._self_gravity_force, NullSelfGravity)
    with pytest.raises(ValueError, match=r"^Some of the Sim's particles have no softening, which DirectSum "
                                         r"needs\. Pass a solver that needs none, e\.g\. solver=None\.$"):
        Sim.from_snapshot(sim, index=-1, solver=DirectSum())


def test_the_new_sim_runs_into_its_own_output_dir(tmp_path):
    sim = _ran()
    new = Sim.from_snapshot(sim, t=0.1, output_dir=tmp_path / 'new')
    new.run(**{**RUN, 't_end': 0.2})
    loaded = Sim.load(tmp_path / 'new')
    np.testing.assert_array_equal(loaded.times, new.times)
    np.testing.assert_array_equal(loaded.pos(), new.pos())


def test_an_output_dir_holding_a_run_is_refused(tmp_path):
    _ran(output_dir=tmp_path / 'run')
    with pytest.raises(FileExistsError, match="already holds a run"):
        Sim.from_snapshot(_ran(), index=-1, output_dir=tmp_path / 'run')


# --- what it can start from ----------------------------------------------------------- #

def test_a_loaded_sim_starts_a_sim_as_the_one_it_was_saved_from_does(tmp_path):
    ran = _ran(output_dir=tmp_path / 'run')
    loaded = Sim.load(tmp_path / 'run')
    new, direct = Sim.from_snapshot(loaded, t=0.1), Sim.from_snapshot(ran, t=0.1)
    assert new._self_gravity_force is loaded._self_gravity_force
    assert all(a is b for a, b in zip(_forces(new), _forces(loaded))) and len(_forces(new)) == 1
    for each in (new, direct):
        each.run(**{**RUN, 't_end': 0.2})
    np.testing.assert_array_equal(new.pos(), direct.pos())
    np.testing.assert_array_equal(new.vel(), direct.vel())


def test_a_loaded_sim_whose_solver_couldnt_be_loaded_needs_a_solver(tmp_path, monkeypatch):
    _ran(output_dir=tmp_path / 'run')
    read = simulation_module.read_run

    def unknown_solver(directory):
        run = read(directory)
        run['settings']['run']['self_gravity']['class'] = 'NoSuchSolver'
        return run
    monkeypatch.setattr(simulation_module, 'read_run', unknown_solver)
    with pytest.warns(UserWarning, match="self-gravity solver couldn't be loaded"):
        loaded = Sim.load(tmp_path / 'run')
    with pytest.raises(RuntimeError, match=r"^The run's self-gravity solver couldn't be loaded\. "
                                           r"Pass solver=\.\.\. to make a Sim from it\.$"):
        Sim.from_snapshot(loaded, index=-1)
    given = DirectSum()
    assert Sim.from_snapshot(loaded, index=-1, solver=given)._self_gravity_force is given


def test_a_sim_that_hasnt_run_starts_a_sim_from_its_initial_conditions():
    sim = _sim(t0=1.0)
    new = Sim.from_snapshot(sim, t=1.0)
    np.testing.assert_array_equal(new.times, [1.0])
    np.testing.assert_array_equal(new.pos(t=1.0), sim.pos(t=1.0))
    np.testing.assert_array_equal(new.vel(t=1.0), sim.vel(t=1.0))


# --- what it refuses ------------------------------------------------------------------ #

@pytest.mark.parametrize("pick, error, match", [
    (dict(), TypeError, r"^Give t or index, e\.g\. t=2\.0 or index=-1\.$"),
    (dict(t=0.1, index=1), TypeError, r"^Give t or index, not both\.$"),
    (dict(t=0.12), ValueError, r"isn't an output time"),
    (dict(index=9), IndexError, r"out of range"),
], ids=['neither', 'both', 'not an output time', 'index out of range'])
def test_an_output_that_isnt_one_is_refused(pick, error, match):
    with pytest.raises(error, match=match):
        Sim.from_snapshot(_ran(), **pick)


def test_only_a_sim_with_particles_is_taken(tmp_path):
    for path in ('runs/a', tmp_path):
        with pytest.raises(TypeError, match=rf"^sim must be a Sim\. Got '{type(path).__name__}'\. "
                                            r"Load a saved run with Sim\.load\(path\) first\.$"):
            Sim.from_snapshot(path, index=-1)
    with pytest.raises(TypeError, match=r"^sim must be a Sim\. Got 'int'\.$"):
        Sim.from_snapshot(3, index=-1)
    with pytest.raises(ValueError, match=r"^The Sim has no particles to start from\.$"):
        Sim.from_snapshot(Sim(solver=DirectSum()), index=-1)
