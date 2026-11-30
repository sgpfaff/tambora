"""
Simulation class for tambora.
"""

import contextlib
import numbers
import os
import numpy as np
import warnings
from .component import Component
from ._view import _ParticleView
from ..dynamics import (_runner, Force, SelfGravityForce, FalcON, DirectSum, NullSelfGravity, Conservative,
                        ExternalPotential, Leapfrog)
from ..dynamics.integration import BaseIntegrator

from ..dynamics import forces as _forces
from ..dynamics.forces.CompositeForce import _CompositeConservative, _CompositePlain
from ..units import unit_handler, KMS_TO_KPCGYR
from ..dynamics import diagnostics
from ..ic import ParticleSet
from ..dynamics.integration import StepState
from ..dynamics.integration.recorder import _MemoryRecorder
from ..dynamics.integration.integrate import _check_dt_dt_out, _count_steps, _time_at
from ..io.run_files import RUN_FILE, _FileRecorder, _snapshot_arrays, existing_run, read_run, snapshot_name
import keyword


_UNSET = object()   # an argument the caller didn't give
_METHOD_NAMES = {'falcON': FalcON, 'direct': DirectSum, None: NullSelfGravity}     # a run's name for its solver


def _check_solver(solver):
    """The self-gravity solver a Sim is given; ``FalcON()`` when not given, none for None."""
    if solver is _UNSET:
        return FalcON()
    if solver is None:
        return NullSelfGravity()
    if not isinstance(solver, SelfGravityForce):
        raise TypeError(f"solver must be a self-gravity solver, e.g. FalcON(), or None. Got {type(solver).__name__!r}.")
    return solver


def _check_integrator(integrator):
    """The integrator a run is given; ``Leapfrog()`` when not given."""
    if integrator is None:
        return Leapfrog()
    if not isinstance(integrator, BaseIntegrator):
        raise TypeError(f"integrator must be an integrator, e.g. Leapfrog(). Got {type(integrator).__name__!r}.")
    return integrator


def _solver_settings(solver):
    """*solver* as a run's settings keep it (its class, its method name, and what its ``save`` gives)."""
    name = type(solver).__name__
    method = next((m for m, cls in _METHOD_NAMES.items() if type(solver) is cls), name)
    return {'method': method, 'class': name, **(solver.save() or {})}


def _load_solver(settings):
    """The self-gravity solver a run's *settings* keep, through its class in ``tambora.dynamics.forces``."""
    settings = dict(settings)
    method, name = settings.pop('method', None), settings.pop('class', None)
    if name is None:        # written before solvers saved themselves
        name, cls = method, _METHOD_NAMES.get(method)
    else:
        cls = getattr(_forces, name, None)
    if not (isinstance(cls, type) and issubclass(cls, SelfGravityForce)):
        raise ValueError(f"This tambora has no {name!r} self-gravity solver.")
    return cls.load(settings)


def _check_eps(eps, n):
    """``eps`` as one softening length per particle [kpc], from a number or n values."""
    arr = np.asarray(eps)
    if isinstance(eps, bool) or arr.dtype.kind not in 'iuf':
        raise TypeError(f"eps must be a number or an array of numbers, got {type(eps).__name__}")
    arr = np.array(arr, dtype=np.float64)
    if arr.ndim == 0:
        arr = np.full(n, float(arr))
    elif arr.shape != (n,):
        raise ValueError(f"eps must be a number or one value per particle ({n}), got shape {arr.shape}")
    if not np.all(np.isfinite(arr) & (arr >= 0)):
        raise ValueError("eps must be finite and non-negative")
    return arr


def _check_monitors(monitors):
    """*monitors* as None, False, a name, or a tuple of names."""
    if monitors is None or monitors is False or isinstance(monitors, str):
        return monitors
    try:
        names = tuple(monitors)
    except TypeError:
        names = None
    if names is None or not all(isinstance(name, str) for name in names):
        raise TypeError(f"monitors must be 'auto', a quantity name, a sequence of names, or False; "
                        f"got {monitors!r}.")
    return names


def _check_t0(t0):
    """*t0*, the Sim's start time, as a float."""
    if isinstance(t0, bool) or not isinstance(t0, numbers.Real):
        raise TypeError(f"t0 must be a number, got {type(t0).__name__}.")
    if not np.isfinite(t0):
        raise ValueError(f"t0 must be finite, got {t0}.")
    return float(t0)


def _t_slack(t):
    """Round-off allowed when matching *t* to an output time [Gyr]."""
    return 1e-12 + 1e-10 * abs(t)


def _check_output_dir(output_dir, name='output_dir'):
    """*output_dir*, the directory argument *name*, as an absolute path."""
    try:
        path = os.fspath(output_dir)
    except TypeError:
        path = None
    if not isinstance(path, str):
        raise TypeError(f"{name} must be a path (str or os.PathLike), got {type(output_dir).__name__}.")
    if not path:
        raise ValueError(f"{name} can't be empty: name a directory.")
    path = os.path.abspath(os.path.expanduser(path))
    if os.path.exists(path) and not os.path.isdir(path):
        raise NotADirectoryError(f"{name}={path!r} is a file, not a directory.")
    return path



def _render_table(headers, rows, align=None):
    """Render a Unicode box-drawn table as a list of lines.

    ``rows`` is a sequence of same-length string tuples; ``align`` is an
    optional per-column string of ``'l'``/``'r'`` (default all-left).
    """
    ncol = len(headers)
    align = align or 'l' * ncol
    cells = [[str(c) for c in row] for row in rows]
    widths = [max([len(headers[i])] + [r[i] and len(r[i]) or 0 for r in cells])
              for i in range(ncol)]

    def _row(vals):
        parts = [f"{v:>{widths[i]}}" if align[i] == 'r' else f"{v:<{widths[i]}}"
                 for i, v in enumerate(vals)]
        return "│ " + " │ ".join(parts) + " │"

    rule = lambda l, m, r: l + m.join("─" * (w + 2) for w in widths) + r
    out = [rule("┌", "┬", "┐"), _row(headers), rule("├", "┼", "┤")]
    out += [_row(r) for r in cells]
    out.append(rule("└", "┴", "┘"))
    return out


def _force_label(force):
    """Readable one-line label for an external force in ``Sim.__repr__``."""
    name = type(force).__name__
    backend = getattr(force, "backend", None)
    if backend is not None and hasattr(backend, "describe"):
        return f"{name}({backend.describe()})"
    pot = getattr(force, "_pot", None)
    if pot is None:
        return name
    inner = ("+".join(type(p).__name__ for p in pot)
             if isinstance(pot, (list, tuple)) else type(pot).__name__)
    return f"{name}({inner})"


def _force_records(forces, not_saved=()):
    """Each of *forces* as a run file keeps it (its label and, for a force saved with the run, its class and record).

    A force that couldn't be saved gets the error saving it raised. Those in *not_saved*
    keep only their label.
    """
    records = []
    for force in forces:
        record = {'label': _force_label(force), 'backend': getattr(getattr(force, 'backend', None), 'name', None),
                  'saved': False, 'error': None}
        if not any(force is f for f in not_saved):
            try:
                saved = force.save()
            except Exception as e:
                record['error'] = f"{type(e).__name__}: {e}"
            else:
                if saved is not None:
                    record.update({'saved': True, 'class': type(force).__name__, 'record': saved})
        records.append(record)
    return records


def _load_force(record):
    """The force a run file's *record* was saved from, through its class in ``tambora.dynamics.forces``."""
    if 'class' not in record:       # written before forces saved themselves: a potential
        return ExternalPotential.load({'backend': record['backend'], **record['record']})
    cls = getattr(_forces, record['class'], None)
    if not (isinstance(cls, type) and issubclass(cls, Force)):
        raise ValueError(f"This tambora has no {record['class']!r} force.")
    return cls.load(record['record'])


def _warn_not_saved(label, error, stacklevel):
    warnings.warn(f"{label} can't be saved with the run ({error}). Sim.load will ask for it again. "
                  "Pass save_with_run=False to skip saving it.", stacklevel=stacklevel + 1)


def _every_label(every):
    """How often a hook with this ``every`` fires, for the Sim's repr."""
    return "every step" if every == 1 else f"every {every} steps"


class Sim(_ParticleView):
    """
    Self-gravitating N-body simulation.

    Parameters
    ----------
    solver : SelfGravityForce or None, optional
        What computes the particles' gravity on each other, in the run and in analysis. 
        None for no self-gravity.
        Default: ``FalcON()``.
    output_dir : str or path, optional
        Directory to write the run to, one file per output, instead of keeping it
        in memory; the accessors then read the files. It must not hold a run
        already. Default: None (in memory).
        ``Sim.load(path)`` reads the run back.
    t0 : float, optional
        Time of the initial conditions. The Sim's clock starts here, and ``run`` goes
        from here to its ``t_end``. Default: 0.
        Units: `Gyr`
    """

    _sl = slice(None)

    @property
    def _sim(self):
        return self

    def __init__(self, *, solver=_UNSET, output_dir=None, t0=0.0):
        solver = _check_solver(solver)
        self._t0 = _check_t0(t0)
        self._output_dir = None if output_dir is None else _check_output_dir(output_dir)
        taken = self._run_in_output_dir()
        if taken:
            raise FileExistsError(f"{self._output_dir!r} already holds a run ({taken}). "
                                  "Delete it, or use another output_dir.")
        self._host = None

        # Particle arrays -- built incrementally by add_particles()
        self._init_pos = None     # (N, 3) kpc
        self._init_vel = None     # (N, 3) kpc/Gyr
        self._mass = None         # (N,) Msun
        self._eps = None          # (N,) kpc, NaN where not set
        self._slices = {}         # component name -> slice

        # Snapshot arrays -- populated by run()
        self._positions = None       # (n_snap, N, 3) kpc
        self._velocities = None      # (n_snap, N, 3) kpc/Gyr
        self._cached_self_acc = None # (n_snap, N, 3) kpc/Gyr^2
        # self._cached_ext_acc = None  # (n_snap, N, 3) kpc/Gyr^2
        self._cached_self_pot = None # (n_snap, N)    kpc^2/Gyr^2
  
        self._times = None           # (n_snap,) Gyr
        self._steps = None           # (n_snap,) step of each output
        self._run_settings = None    # the settings of the run that made the outputs
        self._run_forces = None      # that run's external forces, as _force_records gave them
        self._has_run = False
        self._self_gravity_force = solver
        self._conserv_ext_force = _CompositeConservative([]) # conservative external forces
        self._base_ext_force = _CompositePlain([]) # non-conservative external forces
        self._not_saved = [] # external forces added with save_with_run=False
        self._loaded = False # made by Sim.load: can't run
        self._hooks = [] # hooks run during integration

    def _ti(self, t=None, index=None):
        """Snapshot index of output time *t* [Gyr] or position *index*; None for every snapshot."""
        times = self._times
        if index is not None:
            if t is not None:
                raise TypeError("Give t or index, not both.")
            if not isinstance(index, (int, np.integer)):
                raise TypeError(f"index must be an int. Got {type(index).__name__}.")
            if not -len(times) <= index < len(times):
                raise IndexError(f"index={index} is out of range. The run has {len(times)} outputs.")
            return int(index)
        if t is None:
            return None
        if isinstance(t, bool) or not isinstance(t, numbers.Real):
            raise TypeError(f"t must be a time in Gyr. Got {type(t).__name__}.")
        i = int(np.argmin(np.abs(times - t)))
        if abs(times[i] - t) <= _t_slack(t):
            return i
        lo, hi = min(times[0], times[-1]), max(times[0], times[-1])     # dt < 0 runs backwards
        if not lo <= t <= hi:
            raise ValueError(f"t={t} Gyr is outside the run, which covers {lo:g} to {hi:g} Gyr. "
                             "To pick a snapshot by position, use index=.")
        raise ValueError(f"t={t} Gyr isn't an output time. The nearest is {times[i]:.10g} Gyr. "
                         f"Use t=sim.nearest_t({t}) to pick it.")

    def __getattr__(self, name):
        '''
        Access components as attributes, e.g. sim.sat.pos(t=10).
        '''
        if name.startswith("_"):
            raise AttributeError(name)
        slices = self.__dict__.get("_slices", {})
        if name in slices:
            return Component(self, slices[name], name)
        raise AttributeError(
            f"\'{type(self).__name__}\' has no attribute or component named {name!r}"
        )
    
    # --- Setup ---------------------------------------------------------------------------------                                                   

    def add_particles(self, pos, vel=None, mass=None, *, name=None, eps=None):
        """
        Add a component of particles.
        Provide a :class:`~tambora.ic.ParticleSet`, or (pos, vel, mass) directly [kpc, km/s, Msun]::

            sim.add_particles(ps, name='cluster', eps=0.01)
            sim.add_particles(pos, vel, mass, name='cluster', eps=0.01)

        Parameters
        ----------
        pos : (N, 3) array or ParticleSet
            Initial positions of particles, or a ParticleSet holding the positions,
            velocities and masses.
            Units: `kpc`
        vel : (N, 3) array, optional
            Initial velocities of particles. Required unless ``pos`` is a ParticleSet.
            Units: `km/s`
        mass : (N,) array, optional
            Masses of particles. Required unless ``pos`` is a ParticleSet.
            Units: `Msun`
        name : str, optional
            Name of the component, e.g. 'sat' or 'host', to reach it as ``sim.<name>``.
            It must be a Python identifier not starting with '_', and not already
            an attribute of the Sim or of a hook's state. Default: ``component<i>``,
            where i is the component's position (from 0).
        eps : float or (N,) array, optional
            Softening length of the particles, one for all or one each. Required
            unless the Sim was made with ``solver=None``.
            Units: `kpc`

        Returns
        -------
        None
        
        Raises
        ------
        ValueError
            If the component already exists, the name can't be used, the input
            arrays have incompatible shapes, or ``eps`` is missing and the Sim has
            a self-gravity solver.
        TypeError
            If the input types are incorrect, or if a ParticleSet is given together with
            ``vel`` or ``mass``, or neither is given.
        RuntimeError
            If the simulation has already been run.
        """
        if isinstance(pos, ParticleSet):
            if vel is not None or mass is not None:
                raise TypeError("Pass either a ParticleSet or pos, vel and mass, not both.")
            pos, vel, mass = pos.pos, pos.vel, pos.mass
        elif vel is None or mass is None:
            raise TypeError("vel and mass are required unless pos is a ParticleSet.")
        # Copies: the simulation's initial state can't change through the caller's arrays,
        # and a ParticleSet's read-only arrays don't make it read-only.
        pos = np.array(pos, dtype=np.float64)
        vel = np.asarray(vel, dtype=np.float64) * KMS_TO_KPCGYR
        mass = np.array(mass, dtype=np.float64)
        if self._has_run:
            raise RuntimeError("This Sim has run, so its particles are fixed. "
                               "Use Sim.from_snapshot(sim, t=...) to go on with more particles.")
        if name is None:
            i = len(self._slices)
            while f'component{i}' in self._slices:
                i += 1
            name = f'component{i}'
        elif not isinstance(name, str):
            raise TypeError("name must be a string.")
        elif not name.isidentifier() or keyword.iskeyword(name) or name.startswith('_'):
            raise ValueError(f"{name!r} can't be a component name: it must be a Python identifier "
                             "not starting with '_', to be reached as sim.<name>.")
        elif hasattr(type(self), name) or hasattr(StepState, name):
            raise ValueError(f"{name!r} can't be a component name: sim.{name} "
                             f"(or a hook's state.{name}) already means something else.")
        if name in self._slices:
            raise ValueError(f"Component \'{name}\' already exists.")
        if pos.ndim != 2  or pos.shape[1] != 3:
            raise ValueError(f"pos must be shape (N, 3), received {pos.shape}")
        if vel.ndim != 2  or vel.shape[1] != 3:
                raise ValueError(f"vel must be shape (N, 3), received {vel.shape}")
        if mass.ndim != 1:
            raise ValueError(f"mass must be shape (N,), received {mass.shape}")
        if not (pos.shape[0] == vel.shape[0] == mass.shape[0]):
            raise ValueError(f"pos, vel, mass must have same number of particles, received {pos.shape[0]}, {vel.shape[0]}, {mass.shape[0]}.")
        if eps is None and not isinstance(self._self_gravity_force, NullSelfGravity):
            raise ValueError("Particles in a Sim with self-gravity need a softening. "
                             "Give it with eps=..., or make the Sim with solver=None.")
        eps = np.full(pos.shape[0], np.nan) if eps is None else _check_eps(eps, pos.shape[0])

        # Build slice and append to flat arrays
        n = pos.shape[0]
        offset = 0 if self._mass is None else self._mass.shape[0]
        self._slices[name] = slice(offset, offset + n)

        if self._mass is None:
            self._init_pos = pos
            self._init_vel = vel
            self._mass = mass
            self._eps = eps
        else:
            self._init_pos = np.concatenate([self._init_pos, pos])
            self._init_vel = np.concatenate([self._init_vel, vel])
            self._mass = np.concatenate([self._mass, mass])
            self._eps = np.concatenate([self._eps, eps])

        # Build single-snapshot arrays so accessors work immediately
        N = self._mass.shape[0]
        self._positions = self._init_pos.reshape(1, N, 3)
        self._velocities = self._init_vel.reshape(1, N, 3)
        self._times = np.array([self._t0])
        self._steps = np.array([0])

    def _run_in_output_dir(self):
        """The first of a run's files in this Sim's output_dir, or None."""
        return None if self._output_dir is None else existing_run(self._output_dir)

    def add_force(self, force, *, save_with_run=True):
        '''
        Add an external force to the simulation.

        Parameters
        ----------
        force : Force or potential
            An external force (conservative or not), or a potential from a supported
            package, e.g. a galpy ``Potential``, a galpy ``CompositePotential``, or a list
            of galpy potentials. A potential is wrapped in
            :class:`~tambora.dynamics.ExternalPotential`.
        save_with_run : bool, optional
            Whether a run written to disk keeps the force, so ``Sim.load`` can add it again. 
            Default True. False keeps only its label, e.g. for a large potential many runs share. 
            A force whose class has no ``save`` is kept by its label either way.

        Returns
        -------
        None

        Raises
        ------
        RuntimeError
            If the simulation has already been run, or was made by ``Sim.load``.
        TypeError
            If ``force`` is a self-gravity force, or is neither a force nor a potential
            an installed backend can use.
        ValueError
            If this exact force instance is already added, or an equivalently
            configured force is already added (see the force's ``_dedup_key``).
            Adding a duplicate would double-count the field.

        Warns
        -----
        UserWarning
            If a galpy potential has physical outputs turned off.
        UserWarning
            For a Sim with an ``output_dir``, if a potential can't be saved with the run
            (e.g. it holds a lambda). It's kept by its label.
        '''
        if self._loaded:
            raise RuntimeError("This Sim was loaded, so its forces are fixed. Pass forces the run couldn't "
                               "save to Sim.load as forces=[...]. "
                               "Use Sim.from_snapshot(sim, t=...) to go on with other forces.")
        if self._has_run:
            raise RuntimeError("This Sim has run, so its forces are fixed. "
                               "Use Sim.from_snapshot(sim, t=...) to go on with other forces.")
        if not isinstance(force, Force):
            force = ExternalPotential(force)
        self._add_force(force)
        if save_with_run:
            self._warn_if_not_savable(force, stacklevel=2)
        else:
            self._not_saved += getattr(force, 'members', [force])

    def _add_force(self, force):
        def _assign_force(_force):
            if isinstance(_force, SelfGravityForce):
                raise TypeError("The provided force is a self-gravity force, "
                                "not an external force. Self-gravity forces are included"
                                "in the run() method.")
            if not isinstance(_force, Force):
                raise TypeError(
                    f"Expected a Force (Conservative or not) subclass, "
                    f"got {type(_force).__name__!r}."
                )
            # Dedup against forces already added. Rescanned per member so an
            # incoming composite carrying its own duplicate is caught too.
            existing = self._conserv_ext_force.members + self._base_ext_force.members
            if any(_force is m for m in existing):
                raise ValueError(
                    f"This {type(_force).__name__} instance is already added.")
            key = _force._dedup_key()
            if key is not None and any(m._dedup_key() == key for m in existing):
                raise ValueError(
                    f"An equivalently-configured {type(_force).__name__} is already "
                    f"added; adding it again would double-count the field.")
            if isinstance(_force, Conservative):
                self._conserv_ext_force = self._conserv_ext_force + _force
            else:
                self._base_ext_force = self._base_ext_force + _force
        if isinstance(force, _CompositeConservative) or isinstance(force, _CompositePlain):
            for _force in force.members:
                _assign_force(_force)
        else:
            _assign_force(force)

    def _warn_if_not_savable(self, force, stacklevel):
        """For a Sim whose run will be written, warn now about a force in *force* that can't be saved."""
        if self._output_dir is None:
            return
        for _force in getattr(force, 'members', [force]):
            why = _force.save_problem()
            if why:
                _warn_not_saved(_force_label(_force), why, stacklevel=stacklevel + 1)
            
    def add_subhalos(self, pos, vel, mass):
        '''
        Add Plummer sphere subhalos as a component to the simulation. 

        Parameters
        ----------
        pos : (N, 3) array
            Initial positions of subhalos.
            Units: `kpc`
        vel : (N, 3) array
            Initial velocities of subhalos.
            Units: `km/s`
        mass : (N,) array
            Masses of subhalos.
            Units: `Msun`

        Returns
        -------
        None
        
        Raises
        ------
        ValueError
            If the input arrays have incompatible shapes.
        TypeError
            If the input types are incorrect.
        RuntimeError
            If the simulation has already been run.
        '''
        raise NotImplementedError("Adding subhalos as Plummer spheres is not yet implemented. Please sample subhalo particles with ic.sample() and add them as a component with add_particles().")

    def tag(self, name, mask):
        '''
        Define a new component based on a mask.
        '''
        raise NotImplementedError("Tagging components by mask is not yet implemented.")
    
        
    # --- Running the Simulation ------------------------------------------------------------------------------------------

    def run(self, t_end: float, dt: float, dt_out: float, integrator=None,
            cache_self_gravity_acc: bool = True, cache_self_gravity_pot: bool = True,
            progress: bool = True, monitors='auto'):
        """
        Run the simulation to *t_end* [Gyr].

        Parameters
        ----------
        t_end : float
            The time to run to, on the Sim's clock, which starts at ``Sim(t0=...)``.
            Units: `Gyr`
        dt : float
            Timestep for integration.
            Units: `Gyr`
        dt_out : float
            Output interval. Must be a multiple of dt.
            Units: `Gyr`
        integrator : BaseIntegrator, optional
            The time integrator. Default ``Leapfrog()``.
        cache_self_gravity_acc : bool, optional
            Whether to cache the self-gravity acceleration at each output snapshot. Default is True.
        cache_self_gravity_pot : bool, optional
            Whether to cache the self-gravitational potential at each output snapshot. Default is True.
        progress : bool, optional
            Whether to show the progress bar. Default is True.
        monitors : str, sequence of str, or False, optional
            Conservation diagnostics to attach for this run, via
            :class:`~tambora.dynamics.hooks.ConservationMonitor`. ``'auto'``
            (default) picks a sensible set (currently ``('energy',)``). Pass a
            name or sequence of names (e.g. ``('energy',)``) to choose
            explicitly, or ``False`` to attach none. It fires at each output.
            Ignored if you already added
            your own ``ConservationMonitor``; read the results from
            ``sim.monitor``.

        Notes
        -----
        - Self-gravity is computed by the Sim's solver (see ``Sim(solver=...)``), with the
          particles' softening (see ``add_particles`` and ``eps``).

        - If the run stops early (Ctrl-C, or an error in a hook or a force), the outputs
          recorded up to then are kept and the error is raised again. falcON aborting the
          whole process (e.g. on NaN positions) can't be caught, so nothing is kept then.

        - A Sim runs once, even if the run stopped early. Make a new Sim to run again,
          or use ``Sim.from_snapshot`` to go on from one of its outputs. A Sim from
          ``Sim.load`` can't run.

        - A run that stops before its first output leaves nothing in the directory.
        """
        if self._loaded:
            raise RuntimeError(f"This Sim was loaded from {self._output_dir!r} and can't run. "
                               "Use Sim.from_snapshot(sim, t=...) to go on from one of its outputs.")
        if self._has_run:
            again = ("Make a new Sim to run again, "
                     "or use Sim.from_snapshot(sim, t=...) to go on from one of its outputs.")
            if self._output_dir is not None:
                raise RuntimeError(f"This Sim has already run into {self._output_dir!r}. {again} "
                                   "Give it another output_dir.")
            raise RuntimeError(f"This Sim has already run. {again}")
        solver = self._self_gravity_force
        t0 = self._t0
        if t_end < t0 and dt > 0:
            raise ValueError(f"t_end = {t_end:g} is before the Sim's start time, t0 = {t0:g}. "
                             "Give a later t_end, or a negative dt to run backwards.")
        if t_end > t0 and dt < 0:
            raise ValueError(f"t_end = {t_end:g} is after the Sim's start time, t0 = {t0:g}. "
                             "Give a positive dt, or an earlier t_end to run backwards.")
        _check_dt_dt_out(dt, dt_out, t0, t_end)
        t_end, dt, dt_out = float(t_end), float(dt), float(dt_out)
        cache_self_gravity_acc, cache_self_gravity_pot = bool(cache_self_gravity_acc), bool(cache_self_gravity_pot)
        integrator = _check_integrator(integrator)
        # Outside state (e.g. Agama's global units) can invalidate a wrapped
        # potential after it was added; each backend checks for that here.
        for force in self._conserv_ext_force.members + self._base_ext_force.members:
            check = getattr(force, "check_still_valid", None)
            if check is not None:
                check()
        monitors = _check_monitors(monitors)
        taken = self._run_in_output_dir()
        if taken:
            raise FileExistsError(f"{self._output_dir!r} already holds a run ({taken}), which this run "
                                  "would overwrite. Make a new Sim with another output_dir, or delete the old run.")
        n_steps, _, steps_per_output = _count_steps(dt, dt_out, t0, t_end)
        monitor = self._default_monitor(monitors, every=steps_per_output)
        forces = self._conserv_ext_force.members + self._base_ext_force.members
        force_records = _force_records(forces, self._not_saved)
        if self._output_dir is not None:    # warned when added, unless it changed since
            for force, record in zip(forces, force_records):
                if record['error'] and not force.save_problem():
                    _warn_not_saved(record['label'], record['error'], stacklevel=2)
        run_settings = {
            't0': t0, 't_end': t_end, 'dt': dt, 'dt_out': dt_out,
            'n_steps': n_steps, 'steps_per_output': steps_per_output,
            'integrator': {'class': type(integrator).__name__, **(integrator.save() or {})},
            'self_gravity': _solver_settings(solver),
            'cache_self_gravity_acc': cache_self_gravity_acc,
            'cache_self_gravity_pot': cache_self_gravity_pot,
            'monitors': monitors,
            'forces': [record['label'] for record in force_records],
        }

        # Every check passed. The Sim takes the run's hooks with its outputs.
        hooks = self._hooks + ([] if monitor is None else [monitor])
        run_settings['hooks'] = {'names': [type(h).__name__ for h in hooks],
                                 'every': [h.every for h in hooks]}
        for hook in hooks:
            hook.reset()
        if self._output_dir is None:
            recorder = _MemoryRecorder()
        else:
            recorder = _FileRecorder(self._output_dir, settings=self._settings(run_settings), forces=force_records)
        try:
            _runner(
                    self._init_pos, self._init_vel, self._mass,
                    integrator,
                    self._self_gravity_force,
                    self._conserv_ext_force,
                    self._base_ext_force,
                    t0 = t0,
                    t_end = t_end,
                    dt = dt,
                    dt_out = dt_out,
                    return_self_gravity_pot = cache_self_gravity_pot,
                    return_self_gravity_acc = cache_self_gravity_acc,
                    slices = self._slices,
                    hooks = hooks,
                    progress = progress,
                    eps = self._eps if np.isnan(self._eps).any() else self._softening(everyone=True),
                    recorder = recorder,
                )
        except BaseException:
            if recorder.n:
                self._keep_outputs(recorder, run_settings, force_records, hooks)
                try:
                    warnings.warn(f"The run stopped early: the {recorder.n} outputs up to "
                                  f"t = {self._times[-1]:g} Gyr are kept.", stacklevel=2)
                except Exception:   # warnings made errors must not replace the real one
                    pass
            else:
                recorder.abandon()
            raise
        self._keep_outputs(recorder, run_settings, force_records, hooks)

    def _keep_outputs(self, recorder, run_settings, force_records, hooks):
        """Take the outputs *recorder* holds, and the settings, forces and hooks of the run that made them, as this Sim's."""
        (self._positions, self._velocities, self._times,
         self._cached_self_acc, self._cached_self_pot) = recorder.outputs()
        self._steps = np.array(recorder.steps[:len(self._times)], dtype=np.int64)
        self._run_settings = run_settings
        self._run_forces = force_records
        self._hooks[:] = hooks
        self._has_run = True

    def _settings(self, run_settings):
        """``run.h5``'s settings: the components, the particles' mass and softening, and the run's settings.

        The run's settings list its external forces and hooks as ``repr(sim)`` does. The initial
        positions and velocities are the first output's.
        """
        return {
            'components': {
                'names': np.array(list(self._slices)),
                'start': np.array([sl.start for sl in self._slices.values()], dtype=np.int64),
                'stop': np.array([sl.stop for sl in self._slices.values()], dtype=np.int64),
            },
            'particles': {'mass': self._mass, 'eps': self._eps},
            'run': run_settings,
        }

    # --- Hooks -----------------------------------------------------------------------------------

    def add_hook(self, hook):
        '''
        Register a hook to run during integration.

        A hook is called as ``hook(state)`` with a ``StepState`` view of the
        simulation at the current step. Results are typically accumulated on
        the hook object for inspection after ``run()``.

        Parameters
        ----------
        hook : Hook
            The hook to run, e.g. ``ConservationMonitor(every=10)`` or a subclass
            of ``tambora.dynamics.hooks.Hook``. It fires every ``hook.every`` steps.

        Returns
        -------
        None

        Raises
        ------
        RuntimeError
            If the simulation has already been run.
        TypeError
            If ``hook`` is not a ``Hook``, or has no ``every``.
        ValueError
            If this exact hook instance has already been registered, or if an
            equivalently-configured hook is already registered (see the hook's
            ``_dedup_key``).
        '''
        from ..dynamics.hooks import Hook
        from ..dynamics.hooks.base import _check_every
        if self._has_run:
            raise RuntimeError("This Sim has run, so its hooks are fixed. "
                               "Use Sim.from_snapshot(sim, t=...) to go on with other hooks.")
        if not isinstance(hook, Hook):
            raise TypeError(f"hook must be a Hook, e.g. ConservationMonitor(every=10) or a subclass of Hook. "
                            f"Got {type(hook).__name__!r}.")
        if getattr(hook, 'every', None) is None:
            raise TypeError(f"{type(hook).__name__} has no every. "
                            "Call super().__init__(every=...) in its __init__.")
        _check_every(hook.every)
        if any(existing is hook for existing in self._hooks):
            raise ValueError("This hook instance is already registered. Construct a "
                             "separate instance to run it more than once.")
        key = hook._dedup_key()
        if key is not None and any(h._dedup_key() == key for h in self._hooks):
            # two hooks with equal non-None keys are duplicates.
            raise ValueError(
                f"An equivalently-configured {type(hook).__name__} is already "
                f"registered. Change its configuration, or reuse the existing hook.")
        self._hooks.append(hook)

    def _default_monitor(self, monitors, every):
        '''This run's default ``ConservationMonitor``, or None (called from ``run``).

        ``monitors`` is ``'auto'`` (default is currently ``('energy',)``),
        ``False``/``None`` to disable, or an explicit quantity name / sequence of
        names. None if you added a ``ConservationMonitor`` yourself, so yours
        always wins over the default.
        '''
        from ..dynamics.hooks import ConservationMonitor
        if monitors is False or monitors is None:
            return None
        if any(isinstance(hook, ConservationMonitor) for hook in self._hooks):
            return None
        if isinstance(monitors, str):
            track = ('energy',) if monitors == 'auto' else (monitors,)
        else:
            track = tuple(monitors)
        return ConservationMonitor(track=track, every=every) if track else None

    @property
    def hooks(self):
        '''Registered hooks, in registration order.

        Read-only: returns a shallow copy, so the returned sequence cannot be
        used to add or remove hooks. Use ``add_hook`` for that.
        '''
        return tuple(self._hooks)

    @property
    def monitor(self):
        '''The attached :class:`ConservationMonitor`, or None if there isn't one.

        Convenience handle for the monitor ``run`` adds by default::

            sim.run(t_end=1., dt=0.01, dt_out=0.1)
            sim.monitor.drift['energy'][-1]
        '''
        from ..dynamics.hooks import ConservationMonitor
        for hook in self._hooks:
            if isinstance(hook, ConservationMonitor):
                return hook
        return None

    @property
    def components(self) -> tuple:
        '''Component views in insertion order.

        Read-only tuple. Each :class:`Component` carries its own ``name`` and
        the usual accessors, so you can loop directly::

            for c in sim.components:
                print(c.name, len(c.mass), c.mass.sum())

        Lookup by name is unchanged: ``sim.<name>``.
        '''
        return tuple(Component(self, sl, name) for name, sl in self._slices.items())

    def __repr__(self):
        n_total = 0 if self._mass is None else self._mass.shape[0]
        m_total = 0.0 if self._mass is None else float(self._mass.sum())
        n_comp = len(self._slices)

        # -- metadata header --
        if self._has_run and self._times is not None:
            status = (f"run: {len(self._times)} snapshots, "
                      f"t = {self._times[0]:g} -> {self._times[-1]:g} Gyr")
        else:
            status = "not run"
        lines = [f"Sim — {status}",
                 f"  {n_total} particles in {n_comp} "
                 f"component{'' if n_comp == 1 else 's'}, {m_total:.2e} Msun total",
                 ""]

        def _section(title, table_or_none):
            lines.append(f"  {title}")
            if table_or_none is None:
                lines.append("    (none)")
            else:
                lines.extend("  " + ln for ln in table_or_none)

        # -- components --
        comp_rows = [(name, str(len(self._mass[sl])), f"{self._mass[sl].sum():.2e}")
                     for name, sl in self._slices.items()]
        _section("Components",
                 _render_table(["name", "particles", "mass [Msun]"], comp_rows,
                               align='lrr') if comp_rows else None)
        lines.append("")

        # -- external forces --
        forces = list(self._conserv_ext_force.members) + list(self._base_ext_force.members)
        _section("External forces",
                 _render_table(["force"], [(_force_label(f),) for f in forces])
                 if forces else None)
        lines.append("")

        # -- hooks --
        hook_rows = [(type(h).__name__, _every_label(h.every)) for h in self._hooks]
        _section("Hooks",
                 _render_table(["hook", "fires"], hook_rows) if hook_rows else None)

        return "\n".join(lines)

    # --- Energy Accessors -----------------------------------------------------------------

    # --- Potential Energy --- #

    @unit_handler('energy')
    def self_potential(self, t=None, *, index=None, solver=None) -> np.ndarray:
        '''
        Self-gravitational potential of particles at *t*.

        Units: `Msun km^2 / s^2`

        Parameters
        ----------
        t : float, optional
            Output time [Gyr], one of ``sim.times`` (``sim.nearest_t`` snaps to one).
            None, the default, gives every output.
        index : int, optional
            Position of the snapshot in ``sim.times``, in place of *t*. -1 is the last.
        solver : SelfGravityForce, optional
            A solver to compute the self-gravity afresh with, one snapshot at a time.
            By default the values the run saved are used where they apply, and the
            Sim's solver otherwise.

        Returns
        -------
        self_pot : (len(t), n_particles) array
            Self-gravitational potential of each particle at each snapshot.

            Units: `Msun km^2 / s^2`
        '''
        i = self._ti(t, index)
        return self._mass * self._self_gravity(i, solver, True, potential=True)

    @unit_handler('energy')
    def PE(self, t=None, *, index=None, solver=None) -> np.ndarray:
        '''
        Total potential energy of particles at *t*.

        Units: `Msun km^2 / s^2`

        Parameters
        ----------
        t : float, optional
            Output time [Gyr], one of ``sim.times`` (``sim.nearest_t`` snaps to one).
            None, the default, gives every output.
        index : int, optional
            Position of the snapshot in ``sim.times``, in place of *t*. -1 is the last.
        solver : SelfGravityForce, optional
            A solver to compute the self-gravity afresh with, one snapshot at a time.
            By default the values the run saved are used where they apply, and the
            Sim's solver otherwise.

        Returns
        -------
        PE : (len(t), n_particles) array
            Total potential energy of each particle at each snapshot.
            Units: `Msun km^2 / s^2`
        '''
        i = self._ti(t, index)
        return (self.self_potential(index=i, solver=solver, return_internal=True)
                + self.compute_external_pot(index=i, return_internal=True))

    # --- Total Energy --- #

    @unit_handler('energy')
    def energy(self, t=None, *, index=None, solver=None):
        """
        Energy of particles at *t*.
        
        Units:  `Msun km^2 / s^2`

        Parameters
        ----------
        t : float, optional
            Output time [Gyr], one of ``sim.times`` (``sim.nearest_t`` snaps to one).
            None, the default, gives every output.
        index : int, optional
            Position of the snapshot in ``sim.times``, in place of *t*. -1 is the last.
        solver : SelfGravityForce, optional
            A solver to compute the self-gravity afresh with, one snapshot at a time.
            By default the values the run saved are used where they apply, and the
            Sim's solver otherwise.

        Returns
        -------
        energy : (len(t), n_particles) array
            Total energy of each particle at each snapshot.
            Units: `Msun km^2 / s^2`
        """
        i = self._ti(t, index)
        return self.KE(index=i, return_internal=True) + self.PE(index=i, solver=solver, return_internal=True)

    @unit_handler('energy')
    def system_energy(self, t=None, *, index=None, solver=None):
        r"""
        Total conserved system energy at *t*.
        
        Units: `Msun km^2 / s^2`

        .. math::

            E = \sum_i \frac{1}{2} m_i |v_i|^2 + \frac{1}{2} \sum_i m_i \Phi_{\text{self},i} + \sum_i m_i \Phi_{\text{ext},i}


        Parameters
        ----------
        t : float, optional
            Output time [Gyr], one of ``sim.times`` (``sim.nearest_t`` snaps to one).
            None, the default, gives every output.
        index : int, optional
            Position of the snapshot in ``sim.times``, in place of *t*. -1 is the last.
        solver : SelfGravityForce, optional
            A solver to compute the self-gravity afresh with, one snapshot at a time.
            By default the values the run saved are used where they apply, and the
            Sim's solver otherwise.

        Returns
        -------
        energy : float
            Total energy of the system at time t.
            Units: :math:`Msun km^2 / s^2`
        """
        i = self._ti(t, index)
        return (np.sum(self.KE(index=i, return_internal=True), axis=-1)
                + 0.5 * np.sum(self.self_potential(index=i, solver=solver, return_internal=True), axis=-1)
                + np.sum(self.compute_external_pot(index=i, return_internal=True), axis=-1))

    def dE(self, t=None, *, index=None, solver=None):
        '''
        Percent change in total energy over the simulation time.

        Parameters
        ----------
        t : float, optional
            Output time [Gyr], one of ``sim.times`` (``sim.nearest_t`` snaps to one).
            None, the default, gives every output.
        index : int, optional
            Position of the snapshot in ``sim.times``, in place of *t*. -1 is the last.
        solver : SelfGravityForce, optional
            A solver to compute the self-gravity afresh with, one snapshot at a time.
            By default the values the run saved are used where they apply, and the
            Sim's solver otherwise.

        Returns
        -------
        dE : (n_snaps,) array
            Percent change in total energy at each snapshot.
        '''
        i = self._ti(t, index)
        if i is None:
            if solver is None and self._cached_self_pot is not None:
                Es = self.system_energy(return_internal=True)
            else:
                Es = np.array([self.system_energy(index=k, solver=solver, return_internal=True)
                               for k in range(len(self._times))])
            return np.abs((Es - Es[0]) / Es[0])
        E0 = self.system_energy(index=0, solver=solver, return_internal=True)
        return np.abs((self.system_energy(index=i, solver=solver, return_internal=True) - E0) / E0)

    # --- Virial Ratio --- #

    def virial_ratio(self, t=None, *, index=None, solver=None):
        r'''
        Virial ratio :math:`2K/|W|` of the particles at *t*: 1 in equilibrium.

        .. math::

            K = \frac{1}{2} \sum_i m_i |v_i - v_{\rm cm}|^2, \qquad
            W = \sum_i m_i (x_i - x_{\rm cm}) \cdot a_i,

        about the particles' center of mass, where :math:`a_i` is the acceleration from
        self-gravity and the external forces.

        Parameters
        ----------
        t : float, optional
            Output time [Gyr], one of ``sim.times`` (``sim.nearest_t`` snaps to one).
            None, the default, gives every output.
        index : int, optional
            Position of the snapshot in ``sim.times``, in place of *t*. -1 is the last.
        solver : SelfGravityForce, optional
            A solver to compute the self-gravity afresh with, one snapshot at a time.
            By default the values the run saved are used where they apply, and the
            Sim's solver otherwise.

        Returns
        -------
        virial_ratio : float or (n_snaps,) array
            Virial ratio at each snapshot.
        '''
        i = self._ti(t, index)
        acc = (self.external_acc(index=i, return_internal=True)
               + self.self_gravity(index=i, solver=solver, return_internal=True))
        return diagnostics.virial_ratio(self.pos(index=i, return_internal=True), self.vel(index=i, return_internal=True),
                                        self._mass, acc)

    # --- Acceleration Accessors -----------------------------------------------------------------

    # --- Self-Gravity --- #

    @unit_handler('acceleration')
    def self_gravity(self, t=None, *, index=None, solver=None):
        '''
        The self-gravity acceleration (ax, ay, az) 
        of each particle at *t*.
        
        Units: `km / s^2`

        Parameters
        ----------
        t : float, optional
            Output time [Gyr], one of ``sim.times`` (``sim.nearest_t`` snaps to one).
            None, the default, gives every output.
        index : int, optional
            Position of the snapshot in ``sim.times``, in place of *t*. -1 is the last.
        solver : SelfGravityForce, optional
            A solver to compute the self-gravity afresh with, one snapshot at a time.
            By default the values the run saved are used where they apply, and the
            Sim's solver otherwise.

        Returns
        -------
        self_acc : (n_snaps, N, 3) array
            Self-gravity acceleration of each particle at each snapshot.
            [ax, ay, az]
            Units: `km / s^2`
        '''
        i = self._ti(t, index)
        return self._self_gravity(i, solver, True)

    @unit_handler('acceleration')
    def self_ax(self, t=None, *, index=None, solver=None):
        '''
        x-component of self-gravity acceleration on each particle at *t*.
        
        Units: `km / s^2`

        Parameters
        ----------
        t : float, optional
            Output time [Gyr], one of ``sim.times`` (``sim.nearest_t`` snaps to one).
            None, the default, gives every output.
        index : int, optional
            Position of the snapshot in ``sim.times``, in place of *t*. -1 is the last.
        solver : SelfGravityForce, optional
            A solver to compute the self-gravity afresh with, one snapshot at a time.
            By default the values the run saved are used where they apply, and the
            Sim's solver otherwise.

        Returns
        -------
        self_ax : (n_snaps, N) array
            x-component of self-gravity acceleration of 
            each particle at each snapshot.
            Units: `km / s^2`
        '''
        i = self._ti(t, index)
        return self.self_gravity(index=i, solver=solver, return_internal=True)[..., 0]

    @unit_handler('acceleration')
    def self_ay(self, t=None, *, index=None, solver=None):
        '''
        y-component of self-gravity acceleration on each particle at *t*.
        
        Units: `km / s^2`

        Parameters
        ----------
        t : float, optional
            Output time [Gyr], one of ``sim.times`` (``sim.nearest_t`` snaps to one).
            None, the default, gives every output.
        index : int, optional
            Position of the snapshot in ``sim.times``, in place of *t*. -1 is the last.
        solver : SelfGravityForce, optional
            A solver to compute the self-gravity afresh with, one snapshot at a time.
            By default the values the run saved are used where they apply, and the
            Sim's solver otherwise.

        Returns
        -------
        self_ay : (n_snaps, N) array
            y-component of self-gravity acceleration of 
            each particle at each snapshot.
            Units: `km / s^2`
        '''
        i = self._ti(t, index)
        return self.self_gravity(index=i, solver=solver, return_internal=True)[..., 1]

    @unit_handler('acceleration')
    def self_az(self, t=None, *, index=None, solver=None):
        '''
        z-component of self-gravity acceleration on each particle at *t*.
        
        Units: `km / s^2`

        Parameters
        ----------
        t : float, optional
            Output time [Gyr], one of ``sim.times`` (``sim.nearest_t`` snaps to one).
            None, the default, gives every output.
        index : int, optional
            Position of the snapshot in ``sim.times``, in place of *t*. -1 is the last.
        solver : SelfGravityForce, optional
            A solver to compute the self-gravity afresh with, one snapshot at a time.
            By default the values the run saved are used where they apply, and the
            Sim's solver otherwise.

        Returns
        -------
        self_az : (n_snaps, N) array
            z-component of self-gravity acceleration of 
            each particle at each snapshot.
            Units: `km / s^2`
        '''
        i = self._ti(t, index)
        return self.self_gravity(index=i, solver=solver, return_internal=True)[..., 2]

    # --- Diagnostics -----------------------------------------------------------------

    def plot_energy_diagnostic(self, solver=None, nsnap=None, filename=None):   # pragma: no cover
        '''
        Plot global energy conservation as a function of 
        time.
        
        Parameters
        ----------
        solver : SelfGravityForce, optional
            A solver to compute the self-gravity afresh with, one snapshot at a time.
            By default the values the run saved are used where they apply, and the
            Sim's solver otherwise.
        nsnap : int, optional
            Number of snapshots to use. If None (default), will use all snapshots.
        filename : str, optional
            If provided, will save the plot to the given filename
            instead of showing it.
        '''
        import matplotlib.pyplot as plt

        skip_every = 1 if nsnap is None else max(1, len(self.times) // nsnap)
        plt.figure(figsize=(7,5))
        dE = self.dE(solver=solver)[::skip_every]
        plt.plot(self.times[::skip_every], dE, c='k')
        plt.yscale('log')
        plt.xlabel("Time (Gyr)")
        plt.ylabel("$|\\Delta E / E_0|$")
        plt.title("Energy Conservation")
        if filename is not None:
            plt.savefig(filename, dpi=300, bbox_inches='tight')
        else:
            plt.show()

    def plot_momentum_diagnostic(self, filename=None,
                                 plot_components=True):   # pragma: no cover
        '''
        Plot the relative change in total momentum over the run.

        Parameters
        ----------
        filename : str, optional
            If provided, will save the plot to the given filename
            instead of showing it.
        plot_components : bool, optional
            Whether to plot the time evolution of the total px, py, pz components. 
            Default is True.

        '''
        import matplotlib.pyplot as plt
        plt.figure(figsize=(7,5))
        if plot_components:
            plt.plot(self.times, (np.sum(self.px(), axis=-1)-np.sum(self.px(index=0), axis=-1))/np.sum(self.px(index=0), axis=-1), alpha=0.5, lw=4, label='$p_x$')
            plt.plot(self.times, (np.sum(self.py(), axis=-1)-np.sum(self.py(index=0), axis=-1))/np.sum(self.py(index=0), axis=-1), alpha=0.5, lw=4, label='$p_y$')
            plt.plot(self.times, (np.sum(self.pz(), axis=-1)-np.sum(self.pz(index=0), axis=-1))/np.sum(self.pz(index=0), axis=-1), alpha=0.5, lw=4, label='$p_z$')
        plt.plot(self.times, np.sum((np.sum(self.p(), axis=-1)-np.sum(self.p(index=0), axis=-1)), axis=-1)/ np.sum(self.p(index=0)), c='k', label='Total')
        plt.xlabel("Time (Gyr)")
        plt.ylabel("$|\\Delta p / p_0|$")
        plt.legend()
        plt.title(f"Momentum Conservation")
        if filename is not None:
            plt.savefig(filename, dpi=300, bbox_inches='tight')
        else:
            plt.show()
        
    
    # --- Properties ---------------------------------------------------------------------
    
    @property
    def mass(self):
        return self._mass

    @property
    def times(self):
        return self._times

    def nearest_t(self, t):
        """
        The output time nearest *t* [Gyr].

        Parameters
        ----------
        t : float
            A time within the run [Gyr].

        Returns
        -------
        float
            The element of ``sim.times`` nearest *t*.
        """
        if isinstance(t, bool) or not isinstance(t, numbers.Real):
            raise TypeError(f"t must be a number. Got {type(t).__name__}.")
        times = self._times
        lo, hi = min(times[0], times[-1]), max(times[0], times[-1])     # dt < 0 runs backwards
        slack = _t_slack(t)
        if not lo - slack <= t <= hi + slack:
            raise ValueError(f"t={t} Gyr is outside the run, which covers {lo:g} to {hi:g} Gyr.")
        return float(times[np.argmin(np.abs(times - t))])

    # --- I/O ------------------------------------------------------------------------------

    def save(self, path):
        """
        Write this Sim's run to the directory *path*, as ``Sim(output_dir=path)`` would have.

        ``Sim.load(path)`` reads it back.

        Parameters
        ----------
        path : str or path
            The directory to write to. It's made if it doesn't exist.

        Raises
        ------
        RuntimeError
            If the Sim hasn't run.
        FileExistsError
            If *path* holds a run.
        NotADirectoryError
            If *path* is a file.

        Warns
        -----
        UserWarning
            If a potential can't be saved (e.g. it holds a lambda). It's kept by its label.

        Notes
        -----
        - A Sim with an ``output_dir``, or a loaded one, is copied.
        - A force is saved through its class's ``save``, as it was when the run started,
          unless added with ``save_with_run=False``. Potentials from supported packages are
          saved this way. Other external forces, and hooks, are kept by their labels only.
        - If saving stops partway (an error, Ctrl-C), the files written are removed.
        """
        if not self._has_run:
            raise RuntimeError("This Sim hasn't run. There's nothing to save.")
        directory = _check_output_dir(path, name='path')
        run, acc, pot = self._run_settings, self._cached_self_acc, self._cached_self_pot
        if self._output_dir is None:        # one written as it ran warned then
            for record in self._run_forces:
                if record['error']:
                    _warn_not_saved(record['label'], record['error'], stacklevel=2)
        recorder = _FileRecorder(directory, settings=self._settings(run), forces=self._run_forces)
        recorder.begin(run['n_steps'] // run['steps_per_output'] + 1, self._mass.shape[0],
                       acc is not None, pot is not None)
        try:
            for i, (step, t) in enumerate(zip(self._steps, self._times)):
                recorder.record(int(step), float(t), self._positions[i], self._velocities[i],
                                None if acc is None else acc[i], None if pot is None else pot[i])
        except BaseException:
            for name in [snapshot_name(i) for i in range(recorder.n)] + [RUN_FILE]:
                with contextlib.suppress(OSError):
                    os.remove(os.path.join(directory, name))
            raise

    @classmethod
    def load(cls, path, forces=None, solver=_UNSET):
        """
        The Sim whose run was written to *path* by ``Sim(output_dir=path)`` or ``sim.save(path)``.

        Parameters
        ----------
        path : str or path
            The run's directory.
        forces : list of Force or potential, optional
            The run's external forces that weren't saved with it, each as given to
            ``add_force``.
        solver : SelfGravityForce or None, optional
            The Sim's solver, in place of the run's. As for ``Sim(solver=...)``.

        Returns
        -------
        Sim

        Raises
        ------
        FileNotFoundError
            If *path* holds no run.
        NotADirectoryError
            If *path* is a file, e.g. ``run.h5`` itself.
        ValueError
            If the run can't be read (e.g., another format, no outputs, or snapshot files
            that don't match ``run.h5``).
        ValueError
            If one of ``forces`` duplicates another, or a potential loaded from the run.
        TypeError
            If one of ``forces`` is neither a force nor a potential an installed backend can use.
        TypeError
            If ``solver`` is neither a self-gravity solver nor None.

        Warns
        -----
        UserWarning
            If the run used external forces that couldn't be loaded and aren't in ``forces``,
            naming them, with the reason for a saved potential that couldn't.
        UserWarning
            If the run's self-gravity solver couldn't be loaded and ``solver`` isn't given, with
            the reason.
        UserWarning
            If the run made fewer outputs than planned: it stopped early, or is still
            running.

        Notes
        -----
        - Snapshots are read from their files when an accessor asks for them.
        - The Sim's solver is the run's, rebuilt through its class's ``load``. Only tambora's
          own solver classes are found. Give another as ``solver``. What the run saved stays
          the run's.
        - The run's saved forces are added again, as the run used them, each through its
          class's ``load``. Only tambora's own force classes are found. Other forces, and
          those added with ``save_with_run=False``, are left out. Give them again as
          ``forces``. A force in ``forces`` stands for one the run names when their labels
          match.
        - Only load runs you trust. Loading a saved potential runs code its run file names.
        - Hooks and their records aren't saved.
        - A loaded Sim can't run again, and nothing can be added to it.
        """
        if solver is not _UNSET:
            solver = _check_solver(solver)
        directory = os.path.abspath(os.path.expanduser(os.fspath(path)))
        run = read_run(directory)
        settings, n = run['settings'], run['n_outputs']
        if n == 0:
            raise ValueError(f"{directory!r} holds no outputs.")
        steps = np.arange(n, dtype=np.int64) * settings['run']['steps_per_output']
        times = _time_at(settings['run']['t0'], settings['run']['dt'], steps)
        if run['last'] != (int(steps[-1]), float(times[-1])):
            raise ValueError(f"{snapshot_name(n - 1)} in {directory!r} has step {run['last'][0]} at "
                             f"t = {run['last'][1]!r} Gyr, but {RUN_FILE} puts output {n - 1} at step "
                             f"{steps[-1]}, t = {float(times[-1])!r} Gyr.")
        sim = cls()
        components = settings['components']
        sim._slices = {str(name): slice(int(start), int(stop)) for name, start, stop
                       in zip(components['names'], components['start'], components['stop'])}
        sim._mass = np.asarray(settings['particles']['mass'], dtype=np.float64)
        sim._eps = np.asarray(settings['particles']['eps'], dtype=np.float64)
        sim._positions, sim._velocities, sim._cached_self_acc, sim._cached_self_pot = _snapshot_arrays(
            directory, n, run['n_particles'], run['keep_self_acc'], run['keep_self_pot'])
        sim._times, sim._steps = times, steps
        sim._t0 = float(settings['run']['t0'])
        sim._run_settings, sim._run_forces = settings['run'], run['forces']
        sim._has_run = sim._loaded = True
        sim._output_dir = directory
        if solver is not _UNSET:
            sim._self_gravity_force = solver
        else:
            try:
                sim._self_gravity_force = _load_solver(settings['run']['self_gravity'])
            except Exception as e:
                sim._self_gravity_force = None
                warnings.warn(f"The run's self-gravity solver couldn't be loaded ({type(e).__name__}: {e}). "
                              "Load again with solver=... to give one.", stacklevel=2)
        not_loaded = []     # (label, what the warning calls it)
        with warnings.catch_warnings(record=True) as from_loading:
            warnings.simplefilter('always')
            for record in run['forces']:
                if not record['saved']:
                    not_loaded.append((record['label'], record['label']))
                    continue
                try:
                    sim._add_force(_load_force(record))
                except Exception as e:
                    not_loaded.append((record['label'], f"{record['label']} ({type(e).__name__}: {e})"))
        for w in from_loading:      # again, so they point at the caller's line
            warnings.warn(w.message, w.category, stacklevel=2)
        given = []
        for force in ([] if forces is None else forces if isinstance(forces, (list, tuple)) else [forces]):
            if not isinstance(force, Force):
                force = ExternalPotential(force)
            sim._add_force(force)
            given += [_force_label(f) for f in getattr(force, 'members', [force])]
        not_loaded = [text for label, text in not_loaded if label not in given]
        if not_loaded:
            warnings.warn(f"{', '.join(not_loaded)} couldn't be loaded. Load again with forces=[...] to "
                          "give them back. Until then, they're left out.", stacklevel=2)
        if n < run['expected_outputs']:
            warnings.warn(f"{directory!r} holds {n} of the {run['expected_outputs']} outputs its run "
                          "was to make. The run stopped early, or is still running.", stacklevel=2)
        return sim

    @classmethod
    def from_snapshot(cls, sim, t=None, *, index=None, output_dir=None, solver=_UNSET):
        """
        A new Sim that starts from one of *sim*'s outputs.

        Parameters
        ----------
        sim : Sim
            The Sim to start from. It may have run, been loaded, or not run yet.
        t : float, optional
            The output's time [Gyr]. Give ``t`` or ``index``.
        index : int, optional
            The output's position, e.g. -1 for the last.
        output_dir : str or path, optional
            As for ``Sim(output_dir=...)``. Default: None (in memory).
        solver : SelfGravityForce or None, optional
            The new Sim's solver. Default: *sim*'s.

        Returns
        -------
        Sim

        Raises
        ------
        TypeError
            If *sim* isn't a Sim, or neither or both of ``t`` and ``index`` are given.
        ValueError
            If ``t`` isn't an output time, if *sim* has no particles, or if the new Sim
            has self-gravity and some particles have no softening.
        IndexError
            If ``index`` is out of range.
        RuntimeError
            If *sim*'s solver couldn't be loaded and ``solver`` isn't given.
        FileExistsError
            If ``output_dir`` already holds a run.

        Notes
        -----
        - Copied: the particles at that output, with their components, masses and
          softening; the external forces, and which aren't saved with a run; the solver.
        - The forces and the solver are the same objects as *sim*'s, not copies. Pass
          ``solver`` for a solver of its own.
        - Not copied: hooks, ``output_dir`` and the outputs.
        - The new Sim's clock starts at the output's time. It hasn't run, so
          particles, forces and hooks can be added.
        """
        if not isinstance(sim, Sim):
            load = " Load a saved run with Sim.load(path) first." if isinstance(sim, (str, os.PathLike)) else ""
            raise TypeError(f"sim must be a Sim. Got {type(sim).__name__!r}.{load}")
        if t is None and index is None:
            raise TypeError("Give t or index, e.g. t=2.0 or index=-1.")
        if sim._mass is None:
            raise ValueError("The Sim has no particles to start from.")
        i = sim._ti(t=t, index=index)
        if solver is _UNSET:
            solver = sim._self_gravity_force
            if solver is None:
                raise RuntimeError("The run's self-gravity solver couldn't be loaded. "
                                   "Pass solver=... to make a Sim from it.")
        new = cls(solver=solver, output_dir=output_dir, t0=float(sim._times[i]))
        if (not isinstance(new._self_gravity_force, NullSelfGravity)
                and np.isnan(sim._eps).any()):
            raise ValueError("Some of the Sim's particles have no softening, which self-gravity needs. "
                             "Pass solver=None.")
        new._slices = dict(sim._slices)
        new._mass, new._eps = sim._mass.copy(), sim._eps.copy()
        new._init_pos, new._init_vel = sim._positions[i].copy(), sim._velocities[i].copy()
        N = new._mass.shape[0]
        new._positions = new._init_pos.reshape(1, N, 3)
        new._velocities = new._init_vel.reshape(1, N, 3)
        new._times = np.array([new._t0])
        new._steps = np.array([0])
        for force in sim._conserv_ext_force.members + sim._base_ext_force.members:
            new._add_force(force)
            if not any(force is f for f in sim._not_saved):
                new._warn_if_not_savable(force, stacklevel=2)
        new._not_saved = list(sim._not_saved)
        return new

    # --- Output to external formats -------------------------------------------------------

    def to_galpy_orbit(self, t):
        raise NotImplementedError('Outputting galpy orbit is not yet supported.')
    