from tambora.dynamics.forces import ExternalForce, ExternalConservativeForce
from tambora.dynamics.forces.CompositeForce import _CompositePlain, _CompositeConservative
import numpy as np
import pytest

class ExampleExternalForce(ExternalForce):
    def __init__(self, multiplier):
        self.multiplier = multiplier
    def acc(self, pos, vel, mass, t):
        return 2 * pos * vel * self.multiplier + np.sum(mass) + t

class ExampleConservativeForce(ExternalConservativeForce):
    def __init__(self, multiplier):
        self.multiplier = multiplier
    def acc(self, pos, t):
        return 2 * pos * self.multiplier + t
    def potential(self, pos, t):
        return np.sum(pos**2) * self.multiplier + t

# --- Composite of ExternalForces ------------------------------------------------------ #

def test_sum_of_base_forces_makes_CompositePlain():
    baseForce1 = ExampleExternalForce(multiplier=1)
    baseForce2 = ExampleExternalForce(multiplier=2)
    composite = baseForce1 + baseForce2
    assert isinstance(composite, _CompositePlain)

def test_base_CompositeForce_requires_pos_vel_mass_t():
    baseForce1 = ExampleExternalForce(multiplier=1)
    baseForce2 = ExampleExternalForce(multiplier=2)
    composite = baseForce1 + baseForce2
    pos = np.array([1.0, 2.0, 3.0])
    vel = np.array([0.5, 0.5, 0.5])
    mass = np.array([1.0, 1.0, 1.0])
    t = 0.0
    # Should not raise an error
    composite.acc(pos, vel, mass, t)
    pytest.raises(TypeError, composite.acc, pos, mass, t)  # missing vel
    pytest.raises(TypeError, composite.acc, pos, vel, t)  # missing mass
    pytest.raises(TypeError, composite.acc, pos, vel, mass)  # missing t

def test_sum_of_base_forces_equals_composite():
    baseForce1 = ExampleExternalForce(multiplier=1)
    baseForce2 = ExampleExternalForce(multiplier=2)
    composite = baseForce1 + baseForce2
    pos = np.array([1.0, 2.0, 3.0])
    vel = np.array([0.5, 0.5, 0.5])
    mass = np.array([1.0, 1.0, 1.0])
    t = 0.0
    expected_acc = baseForce1.acc(pos, vel, mass, t) + baseForce2.acc(pos, vel, mass, t)
    assert np.allclose(composite.acc(pos, vel, mass, t), expected_acc)

def test_composite_of_base_forces_equals_analytic():
    baseForce1 = ExampleExternalForce(multiplier=1)
    baseForce2 = ExampleExternalForce(multiplier=2)
    composite = baseForce1 + baseForce2
    pos = np.array([1.0, 2.0, 3.0])
    vel = np.array([0.5, 0.5, 0.5])
    mass = np.array([1.0, 1.0, 1.0])
    t = 0.0
    expected_acc = 2 * pos * vel * (baseForce1.multiplier + baseForce2.multiplier) + 2*np.sum(mass) + 2*t
    assert np.allclose(composite.acc(pos, vel, mass, t), expected_acc)

# --- Composite of ConservativeForces ------------------------------------------------------ #

def test_sum_of_conservative_forces_makes_CompositeConservative():
    conservativeForce1 = ExampleConservativeForce(multiplier=1)
    conservativeForce2 = ExampleConservativeForce(multiplier=2)
    composite = conservativeForce1 + conservativeForce2
    assert isinstance(composite, _CompositeConservative) and isinstance(composite, ExternalConservativeForce)

def test_sum_of_conservative_forces_equals_composite():
    conservativeForce1 = ExampleConservativeForce(multiplier=1)
    conservativeForce2 = ExampleConservativeForce(multiplier=2)
    composite = conservativeForce1 + conservativeForce2
    pos = np.array([1.0, 2.0, 3.0])
    mass = np.array([1.0, 1.0, 1.0])
    t = 0.0
    expected_acc = conservativeForce1.acc(pos, t) + conservativeForce2.acc(pos, t)
    assert np.allclose(composite.acc(pos, t), expected_acc)

def test_composite_of_conservative_forces_equals_analytic():
    conservativeForce1 = ExampleConservativeForce(multiplier=1)
    conservativeForce2 = ExampleConservativeForce(multiplier=2)
    composite = conservativeForce1 + conservativeForce2
    pos = np.array([1.0, 2.0, 3.0])
    mass = np.array([1.0, 1.0, 1.0])
    t = 0.0
    expected_acc = 2 * pos * (conservativeForce1.multiplier + conservativeForce2.multiplier) + 2*t
    assert np.allclose(composite.acc(pos, t), expected_acc)

def test_composite_potential_equals_sum_of_potentials():
    conservativeForce1 = ExampleConservativeForce(multiplier=1)
    conservativeForce2 = ExampleConservativeForce(multiplier=2)
    composite = conservativeForce1 + conservativeForce2
    pos = np.array([1.0, 2.0, 3.0])
    mass = np.array([1.0, 1.0, 1.0])
    t = 0.0
    expected_potential = conservativeForce1.potential(pos, t) + conservativeForce2.potential(pos, t)
    assert np.allclose(composite.potential(pos, t), expected_potential)

# --- Composite of ExternalForces and ConservativeForces ---------------------------------------------- #

@pytest.mark.parametrize("order", ['plain first', 'conservative first'])
def test_a_force_with_a_potential_and_one_without_dont_add(order):
    plain, conservative = ExampleExternalForce(multiplier=1), ExampleConservativeForce(multiplier=1)
    with pytest.raises(TypeError, match=r"^A force with a potential and one without can't be added together\. "
                                        r"Add each to the Sim with add_force\.$"):
        plain + conservative if order == 'plain first' else conservative + plain


def test_a_sum_calls_its_parts_own_acc():
    pos = np.array([[1., 2., 3.], [4., 5., 6.]])
    vel, mass, t = np.ones_like(pos), np.array([1., 2.]), 0.5
    plain = [ExampleExternalForce(multiplier=m) for m in (1, 2)]
    conservative = [ExampleConservativeForce(multiplier=m) for m in (1, 2)]
    np.testing.assert_array_equal((plain[0] + plain[1]).acc(pos, vel, mass, t),
                                  plain[0].acc(pos, vel, mass, t) + plain[1].acc(pos, vel, mass, t))
    np.testing.assert_array_equal((conservative[0] + conservative[1]).acc(pos, t),
                                  conservative[0].acc(pos, t) + conservative[1].acc(pos, t))
    for f in plain + conservative + [plain[0] + plain[1], conservative[0] + conservative[1]]:
        for name in ('_eval_acc', '_eval_potential', '_eval_acc_and_potential'):
            assert not hasattr(f, name), (f, name)



# --- the one-pass path ------------------------------------------------------------------ #

_POS = np.array([[1., 2., 3.], [4., 5., 6.]])
_VEL = np.array([[0.5, 0.5, 0.5], [1., 1., 1.]])
_MASS = np.array([10., 20.])
_T = 0.5


def test_acc_and_potential_matches_computing_each_separately():
    # The one-pass path exists to avoid sweeping twice; it must agree with the
    # two-sweep answer or the optimisation is a bug.
    f1, f2 = ExampleConservativeForce(multiplier=1), ExampleConservativeForce(multiplier=2)
    composite = f1 + f2
    a, p = composite.acc_and_potential(_POS, _T)
    np.testing.assert_allclose(a, composite.acc(_POS, _T))
    np.testing.assert_allclose(p, composite.potential(_POS, _T))


def test_acc_and_potential_folds_over_three_members():
    # More than two, so a fold that silently used only the first two would fail.
    fs = [ExampleConservativeForce(multiplier=m) for m in (1, 2, 5)]
    composite = fs[0] + fs[1] + fs[2]
    a, p = composite.acc_and_potential(_POS, _T)
    np.testing.assert_allclose(a, sum(f.acc(_POS, _T) for f in fs))
    np.testing.assert_allclose(p, sum(f.potential(_POS, _T) for f in fs))


def test_a_plain_composite_has_no_potential_paths():
    composite = ExampleExternalForce(multiplier=1) + ExampleExternalForce(multiplier=2)
    assert isinstance(composite, _CompositePlain)
    for name in ('potential', 'acc_and_potential'):
        assert not hasattr(composite, name), f"_CompositePlain should not expose {name}"


# --- empty-composite guards ----------------------------------------------------------- #
#
# Every method opens with `if not self.members`. Sim seeds its force slots with
# empty composites (_CompositeConservative([]) / _CompositePlain([])), so these
# run on every force evaluation of every hookless, host-free simulation.

def test_an_empty_conservative_composite_is_a_zero_force():
    empty = _CompositeConservative([])
    np.testing.assert_array_equal(empty.acc(_POS, _T), np.zeros_like(_POS))
    np.testing.assert_array_equal(empty.potential(_POS, _T), np.zeros(len(_POS)))


def test_an_empty_conservative_composite_one_pass_is_zero():
    a, p = _CompositeConservative([]).acc_and_potential(_POS, _T)
    np.testing.assert_array_equal(a, np.zeros_like(_POS))
    np.testing.assert_array_equal(p, np.zeros(len(_POS)))


def test_an_empty_plain_composite_is_a_zero_force():
    np.testing.assert_array_equal(
        _CompositePlain([]).acc(_POS, _VEL, _MASS, _T), np.zeros_like(_POS))


def test_empty_composite_zeros_have_the_shape_of_pos_not_a_scalar():
    # This is why Sim can seed empty composites and still report a proper
    # (N, 3) external_acc for a sim with no external force.
    assert _CompositeConservative([]).acc(_POS, _T).shape == _POS.shape
    assert _CompositePlain([]).acc(_POS, _VEL, _MASS, _T).shape == _POS.shape
