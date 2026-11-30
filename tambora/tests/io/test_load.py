"""Sim.load: a streamed run read back from its directory."""

import os
import shutil
import warnings

import h5py
import numpy as np
import pytest
from galpy import potential as gp

from tambora.dynamics import DirectSum, FalcON
from tambora.io import run_files
from tambora.io.run_files import RUN_FILE, snapshot_name
from tambora.simulation import Sim
from tambora.tests.io.test_streaming_sim import RUN, _assert_same_run, _Drag, _files, _Note, _sim, _Stop


def _load(directory):
    with warnings.catch_warnings():
        warnings.simplefilter('error')      # a finished run loads without warnings
        return Sim.load(directory)


@pytest.mark.parametrize("run", [
    {}, dict(cache_self_gravity_acc=False, cache_self_gravity_pot=False), dict(cache_self_gravity_pot=False),
    dict(solver=None), dict(solver=FalcON(theta=0.4)), dict(t_end=-0.2, dt=-0.01, dt_out=-0.05),
    dict(t0=1.5, t_end=1.73), dict(monitors=False),
], ids=['default', 'no caches', 'no pot', 'no self-gravity', 'falcON', 'backward', 'later t0, uneven end',
        'no monitor'])
def test_a_loaded_run_is_the_run_kept_in_memory_bit_for_bit(tmp_path, run):
    solver = {name: value for name, value in run.items() if name in ('solver', 't0')}
    run = {name: value for name, value in run.items() if name not in ('solver', 't0')}
    disk, memory = _sim(output_dir=tmp_path / 'run', **solver), _sim(**solver)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')     # the uneven end
        disk.run(**{**RUN, **run})
        memory.run(**{**RUN, **run})
    sim = _load(tmp_path / 'run')
    _assert_same_run(sim, memory)
    assert sim._slices == memory._slices
    for name in ('_mass', '_eps'):
        a, b = getattr(sim, name), getattr(memory, name)
        assert a.dtype == b.dtype and np.array_equal(a, b, equal_nan=True), name
    np.testing.assert_array_equal(sim.b.vel(index=2), memory.b.vel(index=2))
    np.testing.assert_array_equal(sim.a.KE(), memory.a.KE())
    if memory._cached_self_pot is not None:
        np.testing.assert_array_equal(sim.system_energy(), memory.system_energy())
    assert repr(sim).splitlines()[:2] == repr(memory).splitlines()[:2]


def test_a_run_without_softening_loads(tmp_path):
    def test_particles(**kwargs):
        rng = np.random.default_rng(1)
        sim = Sim(solver=None, **kwargs)
        sim.add_particles(rng.normal(size=(10, 3)) + 8, rng.normal(size=(10, 3)) * 200, np.zeros(10), name='stars')
        sim.add_force(gp.NFWPotential(ro=8, vo=220))
        return sim
    disk, memory = test_particles(output_dir=tmp_path / 'run'), test_particles()
    disk.run(**RUN)
    memory.run(**RUN)
    sim = _load(tmp_path / 'run')
    assert np.isnan(sim._eps).all()
    _assert_same_run(sim, memory)
    np.testing.assert_array_equal(sim.external_acc(index=2), memory.external_acc(index=2))


def test_load_takes_a_path_as_sim_does(tmp_path, monkeypatch):
    _sim(output_dir=tmp_path / 'run').run(**RUN)
    monkeypatch.setenv('HOME', str(tmp_path))
    for path in ('~/run', str(tmp_path / 'run') + os.sep, tmp_path / 'run'):
        assert _load(path)._output_dir == str(tmp_path / 'run')


def test_load_reads_only_run_h5_and_the_last_snapshots_clock(tmp_path, monitor_reads):
    _sim(output_dir=tmp_path / 'run').run(**RUN)
    sim = Sim.load(str(tmp_path / 'run'))
    assert monitor_reads == [RUN_FILE, snapshot_name(4)]
    monitor_reads.clear()
    sim.a.pos(index=1)
    assert monitor_reads == [snapshot_name(1)]


@pytest.fixture
def monitor_reads(monkeypatch):
    opened, open_for_reading = [], run_files._open_for_reading

    def spy(path):
        opened.append(os.path.basename(path))
        return open_for_reading(path)
    monkeypatch.setattr(run_files, '_open_for_reading', spy)
    return opened


def _with_forces(sim):
    sim.add_force(_Drag())
    sim.add_force([gp.NFWPotential(ro=8, vo=220), gp.MiyamotoNagaiPotential(ro=8, vo=220)])
    return sim


FORCES_NOT_LOADED = r"^_Drag couldn't be loaded. Load again with forces=\[...\] to give them back"


def test_loading_a_run_adds_its_potential_again_and_names_the_forces_it_cant(tmp_path):
    run = _with_forces(_sim(output_dir=tmp_path / 'run'))
    run.run(**RUN)
    with pytest.warns(UserWarning, match=FORCES_NOT_LOADED) as caught:
        sim = Sim.load(tmp_path / 'run')
    assert len(caught) == 1
    assert [repr(f) for f in sim._conserv_ext_force.members] == [repr(f) for f in run._conserv_ext_force.members]
    assert sim._base_ext_force.members == []


@pytest.mark.parametrize("force", [lambda: _Drag(), lambda: gp.PlummerPotential(ro=8, vo=220)],
                         ids=['a force', 'a potential'])
def test_a_loaded_sim_refuses_a_force_added_afterwards(tmp_path, force):
    _with_forces(_sim(output_dir=tmp_path / 'run')).run(**RUN)
    sim = Sim.load(tmp_path / 'run', forces=[_Drag()])
    with pytest.raises(RuntimeError, match=r"^This Sim was loaded, so its forces are fixed\. Pass forces the run "
                                           r"couldn't save to Sim\.load as forces=\[\.\.\.\]\. Use "
                                           r"Sim\.from_snapshot\(sim, t=\.\.\.\) to go on with other forces\.$"):
        sim.add_force(force())
    assert len(sim._conserv_ext_force.members + sim._base_ext_force.members) == 2


@pytest.mark.parametrize("forces", [[_Drag()], (_Drag(),), _Drag()], ids=['a list', 'a tuple', 'one force'])
def test_a_force_given_to_load_is_added_and_isnt_named_as_missing(tmp_path, forces):
    run = _with_forces(_sim(output_dir=tmp_path / 'run'))
    run.run(**RUN)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        sim = Sim.load(tmp_path / 'run', forces=forces)
    assert [repr(f) for f in sim._conserv_ext_force.members] == [repr(f) for f in run._conserv_ext_force.members]
    assert [type(f) for f in sim._base_ext_force.members] == [_Drag]


@pytest.mark.parametrize("give, still_missing", [
    (lambda: _Drag(), r"^ExternalPotential\(NFWPotential\) couldn't be loaded"),
    (lambda: gp.NFWPotential(ro=8, vo=220), r"^_Drag couldn't be loaded"),
], ids=['a force', 'a potential'])
def test_load_names_only_the_forces_it_wasnt_given(tmp_path, give, still_missing):
    run = _sim(output_dir=tmp_path / 'run')
    run.add_force(_Drag())
    run.add_force(gp.NFWPotential(ro=8, vo=220), save_with_run=False)
    run.run(**RUN)
    with pytest.warns(UserWarning, match=still_missing) as caught:
        sim = Sim.load(tmp_path / 'run', forces=[give()])
    assert len(caught) == 1
    assert len(sim._conserv_ext_force.members + sim._base_ext_force.members) == 1


@pytest.mark.parametrize("compute", [
    lambda sim: sim.compute_external_pot(index=1), lambda sim: sim.external_acc(index=1),
    lambda sim: sim.a.external_acc(), lambda sim: sim.energy(index=1), lambda sim: sim.PE(index=1),
    lambda sim: sim.system_energy(), lambda sim: sim.b.energy(t=0), lambda sim: sim.virial_ratio(index=1),
], ids=['compute_external_pot', 'external_acc', 'component external_acc', 'energy', 'PE', 'system_energy',
        'component energy', 'virial_ratio'])
def test_with_the_forces_it_couldnt_load_given_again_a_loaded_run_gives_what_the_run_gave(tmp_path, compute):
    _with_forces(_sim(output_dir=tmp_path / 'run')).run(**RUN)
    memory = _with_forces(_sim())
    memory.run(**RUN)
    sim = Sim.load(tmp_path / 'run', forces=[_Drag()])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')     # on-the-fly external potential
        np.testing.assert_array_equal(compute(sim), compute(memory))


# --- the run's solver ---------------------------------------------------------------------- #

def _loading_with_solver_settings(monkeypatch, change):
    """Sim.load reading run.h5 after *change* changed its record of the solver."""
    import tambora.simulation.simulation as simulation_module
    read = simulation_module.read_run

    def changed(directory):
        run = read(directory)
        change(run['settings']['run']['self_gravity'])
        return run
    monkeypatch.setattr(simulation_module, 'read_run', changed)


SOLVERS = [pytest.param(lambda: FalcON(theta=0.3, kernel=0), id='falcON'),
           pytest.param(lambda: DirectSum(use_C=False), id='direct'),
           pytest.param(lambda: None, id='none')]


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("written", ['now', 'before solvers saved themselves'])
def test_a_loaded_sim_has_the_runs_solver(tmp_path, monkeypatch, solver, written):
    run = _sim(solver=solver(), output_dir=tmp_path / 'run')
    run.run(**RUN)
    if written != 'now':
        _loading_with_solver_settings(monkeypatch, lambda settings: settings.pop('class'))
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        sim = Sim.load(tmp_path / 'run')
    assert sim._self_gravity_force is not run._self_gravity_force
    assert type(sim._self_gravity_force) is type(run._self_gravity_force)
    assert sim._self_gravity_force.save() == run._self_gravity_force.save()


@pytest.mark.parametrize("change, reason", [
    (lambda s: s.update({'class': 'NoSuchSolver'}), r"ValueError: This tambora has no 'NoSuchSolver' self-gravity solver."),
    (lambda s: s.update({'class': 'ExternalPotential'}),
     r"ValueError: This tambora has no 'ExternalPotential' self-gravity solver."),
    (lambda s: (s.pop('class'), s.update(method='tree')), r"ValueError: This tambora has no 'tree' self-gravity solver."),
    (lambda s: s.pop('theta'), r"KeyError: 'theta'"),
], ids=['unknown class', 'a class that is not a solver', 'unknown method in an older run', 'a missing setting'])
def test_a_solver_that_cant_be_loaded_is_warned_about_with_why(tmp_path, monkeypatch, change, reason):
    _sim(solver=FalcON(), output_dir=tmp_path / 'run').run(**RUN)
    _loading_with_solver_settings(monkeypatch, change)
    with pytest.warns(UserWarning, match=r"^The run's self-gravity solver couldn't be loaded \(" + reason) as caught:
        sim = Sim.load(tmp_path / 'run')
    assert len(caught) == 1 and caught[0].filename == __file__ and sim._self_gravity_force is None
    assert str(caught[0].message).endswith("). Load again with solver=... to give one.")
    assert sim.pos().shape == (5, 50, 3)     # the rest of the run loads


@pytest.mark.parametrize("file", ['loads', "can't be loaded"])
def test_a_solver_given_to_load_is_the_sims_in_place_of_the_runs(tmp_path, monkeypatch, file):
    ran = _sim(solver=FalcON(), output_dir=tmp_path / 'run')
    ran.run(**{**RUN, 'cache_self_gravity_pot': False})
    if file != 'loads':
        _loading_with_solver_settings(monkeypatch, lambda s: s.update({'class': 'NoSuchSolver'}))
    given = DirectSum()
    with warnings.catch_warnings():
        warnings.simplefilter('error')      # the run's solver isn't asked for
        sim = Sim.load(tmp_path / 'run', solver=given)
    assert sim._self_gravity_force is given
    np.testing.assert_array_equal(sim.self_potential(index=1), ran.self_potential(index=1, solver=DirectSum()))
    assert not np.array_equal(sim.self_potential(index=1), ran.self_potential(index=1))
    np.testing.assert_array_equal(sim.self_gravity(), ran.self_gravity())      # what the run saved
    assert sim._run_settings['self_gravity']['method'] == 'falcON'


def test_loading_with_solver_none_gives_a_sim_without_self_gravity(tmp_path):
    _sim(output_dir=tmp_path / 'run').run(**{**RUN, 'cache_self_gravity_acc': False})
    sim = Sim.load(tmp_path / 'run', solver=None)
    assert type(sim._self_gravity_force).__name__ == 'NullSelfGravity'
    assert not sim.self_gravity(index=1).any()


@pytest.mark.parametrize("solver, error, message", [
    ('direct', TypeError, r"^solver must be a self-gravity solver, e.g. FalcON\(\), or None. Got 'str'.$"),
], ids=['a name'])
def test_load_checks_its_solver_as_sim_does(tmp_path, solver, error, message):
    with pytest.raises(error, match=message):      # before the run is looked for
        Sim.load(tmp_path / 'no run', solver=solver)


def test_loading_a_run_that_stopped_early_warns_and_keeps_its_outputs(tmp_path):
    disk = _sim(output_dir=tmp_path / 'run')
    disk.add_hook(_Stop(at=12, every=1))
    with pytest.warns(UserWarning, match="stopped early"), pytest.raises(RuntimeError, match="stopped by the test"):
        disk.run(**RUN)
    (tmp_path / 'run' / (snapshot_name(3) + '.1234-0a1b2c3d.tmp')).write_bytes(b'')  # as a killed writer leaves
    with pytest.warns(UserWarning, match=r"holds 3 of the 5 outputs its run was to make. The run stopped early, or is still running."):
        sim = Sim.load(tmp_path / 'run')
    _assert_same_run(sim, disk)


def test_a_loaded_sim_cant_run_again_or_take_particles_or_hooks(tmp_path):
    _sim(output_dir=tmp_path / 'run').run(**RUN)
    files = _files(tmp_path / 'run')
    sim = _load(tmp_path / 'run')
    assert sim.monitor is None and sim.hooks == ()
    with pytest.raises(RuntimeError, match=r"^This Sim was loaded from '.*run' and can't run\. Use "
                                           r"Sim\.from_snapshot\(sim, t=\.\.\.\) to go on from one of its outputs\.$"):
        sim.run(**RUN)
    with pytest.raises(RuntimeError, match="^This Sim has run, so its particles are fixed"):
        sim.add_particles(np.zeros((1, 3)), np.zeros((1, 3)), np.ones(1), name='c')
    with pytest.raises(RuntimeError, match="^This Sim has run, so its hooks are fixed"):
        sim.add_hook(_Note(every=1))
    assert _files(tmp_path / 'run') == files
    shutil.rmtree(tmp_path / 'run')
    with pytest.raises(RuntimeError, match="can't run"):
        sim.run(**RUN)
    assert not (tmp_path / 'run').exists()


def test_a_loaded_sim_keeps_its_start_time(tmp_path):
    _sim(output_dir=tmp_path / 'run', t0=1.5).run(**{**RUN, 't_end': 1.7})
    sim = _load(tmp_path / 'run')
    assert sim.times[0] == 1.5


# --- what load refuses -------------------------------------------------------------- #

def test_a_directory_without_a_run_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="holds no run"):
        Sim.load(tmp_path)
    with pytest.raises(FileNotFoundError, match="holds no run"):
        Sim.load(tmp_path / 'missing')


def test_the_run_file_instead_of_its_directory_is_refused(tmp_path):
    _sim(output_dir=tmp_path / 'run').run(**RUN)
    with pytest.raises(NotADirectoryError, match=r"run\.h5' is a file. Pass the run's directory"):
        Sim.load(tmp_path / 'run' / RUN_FILE)


def test_a_run_without_outputs_is_refused(tmp_path):
    _sim(output_dir=tmp_path / 'run').run(**RUN)
    for f in os.listdir(tmp_path / 'run'):
        if f.startswith('snap_'):
            os.remove(tmp_path / 'run' / f)
    with pytest.raises(ValueError, match="holds no outputs"):
        Sim.load(tmp_path / 'run')


def test_another_file_called_run_h5_is_refused(tmp_path):
    with h5py.File(tmp_path / RUN_FILE, 'w') as f:
        f.attrs['format'] = 'something else'
    with pytest.raises(ValueError, match="isn't a tambora run file"):
        Sim.load(tmp_path)


def test_another_format_version_is_refused(tmp_path):
    _sim(output_dir=tmp_path / 'run').run(**RUN)
    with h5py.File(tmp_path / 'run' / RUN_FILE, 'r+') as f:
        f.attrs['format_version'] = (2, 0)
    with pytest.raises(ValueError, match=r"format version 2\.0; this tambora reads 1\.x"):
        Sim.load(tmp_path / 'run')


@pytest.mark.parametrize("attr, value", [('t', 0.25), ('step', 21)])
def test_snapshots_that_dont_match_run_h5_are_refused(tmp_path, attr, value):
    _sim(output_dir=tmp_path / 'run').run(**RUN)
    with h5py.File(tmp_path / 'run' / snapshot_name(4), 'r+') as f:
        f.attrs[attr] = value
    with pytest.raises(ValueError, match=r"snap_000004.h5 in .* but run.h5 puts output 4 at step 20, t = 0.2"):
        Sim.load(tmp_path / 'run')
