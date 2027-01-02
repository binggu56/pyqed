import numpy as np
import pytest

from pyqed.namd.tsh import (
    FewestSwitchesSurfaceHopping,
    TullyDualAvoidedCrossing,
    TullyExtendedCoupling,
    TullySimpleAvoidedCrossing,
    diabatic_to_adiabatic,
)


@pytest.mark.parametrize(
    "model",
    [
        TullySimpleAvoidedCrossing(),
        TullyDualAvoidedCrossing(),
        TullyExtendedCoupling(),
    ],
)
def test_tully_models_return_consistent_adiabatic_data(model):
    position = np.array([0.37])
    energies, gradients, couplings = model(position)

    assert energies.shape == (2,)
    assert gradients.shape == (2, 1)
    assert couplings.shape == (2, 2, 1)
    assert np.all(np.diff(energies) > 0.0)
    np.testing.assert_allclose(
        couplings + couplings.swapaxes(0, 1), 0.0, atol=1e-14
    )

    eps = 1.0e-6
    finite_difference = (
        model(position + eps)[0] - model(position - eps)[0]
    ) / (2.0 * eps)
    np.testing.assert_allclose(gradients[:, 0], finite_difference, atol=2e-9)


@pytest.mark.parametrize("preset", ["lvc", "qvc"])
def test_vibronic_model_fssh(preset):
    from pyqed.models import pyrazine
    from pyqed.units import fs

    model = getattr(pyrazine, preset)()
    dyn = FewestSwitchesSurfaceHopping(model, seed=7)
    q = np.linspace(-0.2, 0.2, model.nmodes)
    direction = np.linspace(0.1, 0.5, model.nmodes)
    step = 1e-5
    derivative = (model.electronic_hamiltonian(q + step * direction, True)
                  - model.electronic_hamiltonian(q - step * direction, True)) / (2 * step)
    np.testing.assert_allclose(model.electronic_gradient(q, True) @ direction, derivative, atol=1e-10)
    np.testing.assert_allclose(dyn.mass, 1 / model.omega)
    dyn.sample(1, position=q, momentum=direction, initial_state=1).run(dt=0.01 * fs, nt=2)
    np.testing.assert_allclose(np.sum(abs(dyn.amplitude_history)**2, axis=-1), 1.)
    assert np.isfinite(dyn.energy_history).all()


def test_vibronic_tracking_across_uncoupled_crossing():
    from pyqed.qchem.vibronic import LVC

    model = LVC([0., 0.], [1.], np.diag([1., -1.])[:, :, None])
    dyn = FewestSwitchesSurfaceHopping(model).sample(1)
    dyn._evaluate([-0.1], 0)
    energy, _, _ = dyn._evaluate([0.1], 0)
    np.testing.assert_allclose(energy, [0.105, -0.095])
    with pytest.raises(ValueError, match="degenerate"):
        dyn._evaluate([0.], 0)


def test_diabatic_conversion_matches_tully_model_at_a_point():
    model = TullySimpleAvoidedCrossing()
    position = np.array([-0.4])
    hamiltonian, gradient = model.diabatic(position)
    converted = diabatic_to_adiabatic(hamiltonian, gradient)
    expected = model(position)

    np.testing.assert_allclose(converted[0], expected[0])
    np.testing.assert_allclose(converted[1], expected[1])
    np.testing.assert_allclose(abs(converted[2]), abs(expected[2]))


def test_unitary_electronic_step_preserves_norm():
    amplitudes = np.array([1.0, 1.0j]) / np.sqrt(2.0)
    energies = np.array([-0.1, 0.2])
    couplings = np.zeros((2, 2, 1))
    couplings[0, 1, 0] = 0.3
    couplings[1, 0, 0] = -0.3

    propagated, column = FewestSwitchesSurfaceHopping._propagate_amplitudes(
        amplitudes, energies, couplings @ np.array([0.7]), 0.4, 1
    )

    np.testing.assert_allclose(np.linalg.norm(propagated), 1.0, atol=1e-14)


def test_mass_weighted_momentum_rescaling_conserves_energy():
    dynamics = FewestSwitchesSurfaceHopping(
        lambda _: None, nstates=2, ndim=2, mass=[2.0, 5.0]
    )
    momentum = np.array([2.4, -0.7])
    direction = np.array([0.3, 0.8])
    energy_gap = 0.15

    accepted, rescaled = dynamics._rescale_momentum(
        momentum, direction, energy_gap
    )

    assert accepted
    old_kinetic = 0.5 * np.sum(momentum**2 / dynamics.mass)
    new_kinetic = 0.5 * np.sum(rescaled**2 / dynamics.mass)
    np.testing.assert_allclose(new_kinetic + energy_gap, old_kinetic, atol=1e-14)


def test_uphill_hop_is_frustrated_when_energy_is_insufficient():
    dynamics = FewestSwitchesSurfaceHopping(
        lambda _: None, nstates=2, ndim=1, mass=2000.0
    )
    accepted, momentum = dynamics._rescale_momentum(
        np.array([1.0]), np.array([0.2]), energy_gap=0.01
    )

    assert not accepted
    np.testing.assert_allclose(momentum, [1.0])


def test_sample_uses_reproducible_independent_random_streams():
    model = TullySimpleAvoidedCrossing()
    first = FewestSwitchesSurfaceHopping(model, 2, 1, mass=2000.0, seed=12)
    second = FewestSwitchesSurfaceHopping(model, 2, 1, mass=2000.0, seed=12)
    first.sample(4, -5.0, 10.0, position_std=0.2, momentum_std=0.3)
    second.sample(4, -5.0, 10.0, position_std=0.2, momentum_std=0.3)

    np.testing.assert_allclose(first.positions, second.positions)
    np.testing.assert_allclose(first.momenta, second.momenta)
    draws = np.array([rng.random() for rng in first._rngs])
    assert np.unique(draws).size == draws.size


def test_zero_coupling_run_records_histories_and_conserves_energy():
    def evaluator(position):
        x = position[0]
        energies = np.array([0.5 * x * x, 1.0 + 0.5 * x * x])
        gradients = np.array([[x], [x]])
        couplings = np.zeros((2, 2, 1))
        return energies, gradients, couplings

    dynamics = FewestSwitchesSurfaceHopping(
        evaluator, nstates=2, ndim=1, mass=2.0, seed=4
    )
    returned = dynamics.sample(3, position=0.2, momentum=0.4).run(
        dt=0.01, nt=25, nout=6
    )

    assert returned is dynamics
    np.testing.assert_allclose(dynamics.times, [0.0, 0.06, 0.12, 0.18, 0.24, 0.25])
    assert dynamics.position_history.shape == (6, 3, 1)
    assert dynamics.amplitude_history.shape == (6, 3, 2)
    np.testing.assert_array_equal(dynamics.active_states, 0)
    np.testing.assert_allclose(dynamics.population_history[:, 0], 1.0)
    np.testing.assert_allclose(
        np.linalg.norm(dynamics.amplitude_history, axis=2), 1.0, atol=1e-13
    )
    assert np.max(abs(dynamics.energy_history - dynamics.energy_history[0])) < 2e-7


def test_multistate_sharc_probabilities_match_full_propagator():
    from scipy.linalg import expm
    rng = np.random.default_rng(714)
    saw_negative = saw_cap = saw_multiple = False
    for _ in range(160):
        energies = rng.normal(size=4)
        d = rng.normal(size=(4, 4))
        d -= d.T.copy()
        c = rng.normal(size=4) + 1j*rng.normal(size=4)
        c /= np.linalg.norm(c)
        state = rng.integers(4)
        u = expm(-1j*np.diag(energies) - d)
        final = u @ c
        actual, column = FewestSwitchesSurfaceHopping._propagate_amplitudes(
            c, energies, d, 1., state)
        np.testing.assert_allclose(actual, final, atol=1e-13)
        np.testing.assert_allclose(column, u[:, state], atol=1e-13)
        expected = np.zeros(4)
        pop = abs(c[state])**2
        loss = 1.-abs(final[state])**2/pop
        if loss > 0:
            terms = (final*u[:, state].conj()*c[state].conj()).real
            expected = loss*terms/(pop-terms[state])
            expected[state] = 0.
            saw_negative |= min(expected) < 0
            expected = np.maximum(expected, 0.)
            saw_cap |= expected.sum() > 1.
            saw_multiple |= np.count_nonzero(expected) > 1
            expected /= max(1., expected.sum())
        probs = FewestSwitchesSurfaceHopping.hop_probabilities(c, actual, state, column)
        np.testing.assert_allclose(probs, expected, atol=1e-13)
    assert saw_negative and saw_cap and saw_multiple


def test_two_state_hop_uses_fractional_population_loss():
    c = np.array([1., 0.])
    final = np.array([.8, .6j])
    f = FewestSwitchesSurfaceHopping.hop_probabilities
    np.testing.assert_allclose(f(c, final, 0, final), [0., .36])
    np.testing.assert_array_equal(f(c, final, 1, np.array([.6j, .8])), [0., 0.])


def test_nearly_diagonal_propagator_does_not_trigger_a_certain_hop():
    old = np.array([1., 0.])
    # One-ulp eigensolver roundoff on a far-asymptotic trajectory.
    col = np.array([np.nextafter(1., 2.), 1.e-14])
    final = np.array([np.nextafter(1., 0.), 1.e-14])
    probs = FewestSwitchesSurfaceHopping.hop_probabilities(old, final, 0, col)
    assert 0 <= probs[1] < 1.e-14


class _MockMolecule:
    natm = 2

    def atom_coords(self, unit=None):
        assert unit == "Bohr"
        return np.array([[0.0, 0.0, -0.7], [0.0, 0.0, 0.7]])

    def atom_mass_list(self, isotope_avg=True):
        assert isotope_avg
        return np.array([1.0, 2.0])


class _MockTDDFT:
    def __init__(self, nac_method="overlap_fd", backend="pyscf"):
        self.mol = _MockMolecule()
        self.nstates = 2
        self.nac_method = nac_method
        self.backend = backend

    def as_scanner(self, *, with_nac=True):
        assert with_nac
        def scanner(coords):
            assert np.asarray(coords).shape in {(6,), (2, 3)}
            return np.array([0.0, 1.0]), np.zeros((2, 6)), np.zeros((2, 2, 6))

        return scanner

    def normal_modes(self):
        frequencies = np.zeros(6)
        frequencies[-1] = 0.5
        modes = np.zeros((6, 2, 3))
        modes[-1, 0, 2] = -0.5
        modes[-1, 1, 2] = 0.5
        return frequencies, modes, np.ones(6), self.mol.atom_coords(unit="Bohr")


def test_from_tddft_infers_geometry_dimensions_and_atomic_unit_masses():
    from pyqed.units import amu2au

    driver = _MockTDDFT()
    dynamics = FewestSwitchesSurfaceHopping.from_method(driver, seed=9)
    dynamics.sample(2, momentum=0.0, initial_state=1)

    assert dynamics.electronic_driver is driver
    assert dynamics.ndim == 6
    np.testing.assert_allclose(
        dynamics.positions,
        np.tile(driver.mol.atom_coords(unit="Bohr").reshape(-1), (2, 1)),
    )
    np.testing.assert_allclose(
        dynamics.mass,
        np.repeat(np.array([1.0, 2.0]) * amu2au, 3),
    )

    analytic = FewestSwitchesSurfaceHopping.from_method(
        _MockTDDFT(nac_method="analytic", backend="pyqed")
    )
    assert analytic.ndim == 6


def test_from_tddft_samples_zero_temperature_wigner_by_default():
    driver = _MockTDDFT(nac_method="analytic", backend="pyqed")
    first = FewestSwitchesSurfaceHopping.from_method(driver, seed=17)
    second = FewestSwitchesSurfaceHopping.from_method(driver, seed=17)

    first.sample(8000, initial_state=1)
    second.sample(8000, initial_state=1)

    np.testing.assert_allclose(first.positions, second.positions)
    np.testing.assert_allclose(first.momenta, second.momenta)
    np.testing.assert_allclose(first.normal_mode_coordinates.var(), 1.0, rtol=0.04)
    np.testing.assert_allclose(first.normal_mode_momenta.var(), 0.25, rtol=0.04)
    assert np.any(abs(first.positions-first.default_position) > 0)
    assert np.any(abs(first.momenta) > 0)


def test_from_tddft_rejects_driver_without_usable_nacs():
    with pytest.raises(ValueError, match="td.nac"):
        FewestSwitchesSurfaceHopping.from_method(
            _MockTDDFT(nac_method="none")
        )


def test_molecular_tracking_is_invariant_to_root_swaps_and_signs_per_trajectory():
    class Driver(_MockTDDFT):
        def __init__(self, change_gauge):
            super().__init__(nac_method='analytic')
            self.nstates = 3
            self.change_gauge = change_gauge
            self.calls = 0

        def as_scanner(self, *, with_nac=True):
            assert with_nac
            return self

        def __call__(self, coords):
            if self.calls == 0:
                assert self.frame is None
            else:
                assert self.frame['call'] == self.calls-1
            swap = self.change_gauge and self.calls > 0 and self.calls % 3 != 0
            self.calls += 1
            basis = np.eye(3)[:, [0, 2, 1]] * [1., -1., 1.] if swap else np.eye(3)
            energies = np.array([0., .2, .3])
            coupling = np.zeros((3, 3, 6))
            coupling[1, 2, 2] = .4
            coupling[2, 1, 2] = -.4
            self.frame = dict(coords=np.asarray(coords), basis=basis, call=self.calls-1,
                        energies=np.diag(basis.T @ np.diag(energies) @ basis),
                        grads=np.zeros((3, 6)),
                        nac=np.einsum('ai,abx,bj->ijx', basis, coupling, basis))

            return self.frame['energies'], self.frame['grads'], self.frame['nac']

        def tracking_overlap(self, left, right):
            return left['basis'].T @ right['basis']

    dynamics = []
    for flip in (False, True):
        dyn = FewestSwitchesSurfaceHopping.from_method(Driver(flip), mass=1., seed=3)
        dyn.sample(2, position=0., momentum=.2, momentum_std=.03, initial_state=1,
                   amplitudes=[0., 1., 1j]).run(dt=.01, nt=6)
        dynamics.append(dyn)
    for field in ('amplitude_history', 'energy_history', 'momentum_history',
                  'active_state_history', 'population_history'):
        np.testing.assert_allclose(getattr(dynamics[0], field), getattr(dynamics[1], field), atol=1e-13)
    # A second run must transport from each trajectory's last electronic frame.
    for dyn in dynamics:
        dyn.run(dt=.01, nt=3)
    np.testing.assert_allclose(dynamics[0].amplitudes, dynamics[1].amplitudes, atol=1e-13)


@pytest.fixture(scope='module')
def molecular_reference():
    pytest.importorskip('pyscf')
    from pyqed.qchem import Molecule, RKS
    mol = Molecule(atom='Li 0 0 0; H .2 0 3.0', unit='bohr', basis='sto-3g')
    mol.build()
    return RKS(mol, xc='lda').run(verbose=0)


def test_real_tda_overlap_nac_is_nonzero_and_drives_fssh(molecular_reference):
    from pyqed.qchem.tddft import TDA
    td = TDA(molecular_reference).run(nstates=1)
    td.nac_method = 'overlap_fd'
    dyn = FewestSwitchesSurfaceHopping.from_method(td, seed=2)
    coords = td.mol.atom_coords().ravel()
    energies, grad, nac = dyn._evaluate(coords)
    assert np.linalg.norm(nac[0, 1]) > 1e-4
    np.testing.assert_allclose(nac + nac.swapaxes(0, 1), 0., atol=1e-12)
    dyn.sample(1, position=coords, momentum=.1, initial_state=1).run(dt=.01, nt=1)
    assert dyn.success
    np.testing.assert_allclose(np.linalg.norm(dyn.amplitudes, axis=1), 1., atol=1e-12)


def test_real_full_tddft_pwa_fssh_and_configuration_guards(monkeypatch):
    pytest.importorskip('pyscf')
    from pyqed.qchem import Molecule, RKS
    from pyqed.qchem.tddft import TDDFT
    mol = Molecule(atom='O 0 0 0; H 0 -1.4 1.1; H 0 1.5 1.2', unit='bohr', basis='sto-3g')
    mol.build()
    reference = RKS(mol, xc='lda').run(verbose=0)
    class DecoratedTDDFT(TDDFT):
        pass
    td = DecoratedTDDFT(reference).run(nstates=2)
    assert td.response_method == 'tddft'
    with pytest.raises(NotImplementedError, match='requires TDA'):
        td.nac_method = 'overlap_fd'
    with pytest.raises(NotImplementedError, match='quadratic'):
        td.nac_method = 'quadratic'
    dyn = FewestSwitchesSurfaceHopping.from_method(td, seed=2)
    assert td._get_geometry_scanner().method == 'tddft'
    from pyscf import gto

    def external_forbidden(*args, **kwargs):
        raise AssertionError('Native FSSH tracking must not use PySCF cross overlaps')

    with monkeypatch.context() as guard:
        guard.setattr(gto, 'intor_cross', external_forbidden)
        guard.setattr(Molecule, 'topyscf', external_forbidden)
        dyn.sample(2, position=td.mol.atom_coords().ravel(), momentum=.1,
                   initial_state=1).run(dt=.01, nt=2)
    assert dyn.success
    assert np.all(np.isfinite(dyn.energy_history))
    td = td.PCM()
    with pytest.raises(NotImplementedError, match='PCM'):
        FewestSwitchesSurfaceHopping.from_method(td)


def test_tddft_using_tda_keeps_tda_scanner(molecular_reference):
    from pyqed.qchem.tddft import TDDFT
    td = TDDFT(molecular_reference).run(nstates=1, using_tda=True)
    td.nac_method = 'overlap_fd'
    assert td._get_geometry_scanner().method == 'tda'


def test_molecular_wigner_modes_have_atomic_unit_metric_and_isotope_scaling(molecular_reference, monkeypatch):
    from pyqed.qchem.tddft import TDDFT
    td = TDDFT(molecular_reference).run(nstates=1)
    dyn = FewestSwitchesSurfaceHopping.from_method(td, seed=5)
    omega, modes, _, center = td.normal_modes()
    import pyqed.qchem.dft.hessian as hessian_module
    def forbidden(*args, **kwargs):
        raise AssertionError('Resampling and isotope changes must reuse the Hessian')
    monkeypatch.setattr(hessian_module, '_displaced_gradient', forbidden)
    flat = modes.reshape(len(omega), -1)
    np.testing.assert_allclose((flat * dyn.mass) @ flat.T, np.eye(len(omega)), atol=1e-10)
    heavy_omega, heavy_modes, _, _ = td.normal_modes(mass=2*dyn.mass)
    np.testing.assert_allclose(heavy_omega, omega/np.sqrt(2), atol=1e-10)
    np.testing.assert_allclose(abs(heavy_modes), abs(modes)/np.sqrt(2), atol=1e-10)
    dyn.sample(1000, initial_state=1)
    np.testing.assert_allclose(dyn.positions.mean(axis=0), center.ravel(), atol=.03)
    displacement = dyn.positions-center.ravel()
    kinetic = np.sum(dyn.momenta**2/dyn.mass, axis=1)/2
    assert .8 < kinetic.mean()/(omega[-1]/4) < 1.2
    assert np.max(np.std(displacement, axis=0)) < 1.0


def test_tda_ground_pwa_matches_translation_corrected_overlap(molecular_reference):
    from pyqed.namd.mf import _TDDFTScanner
    # Compare derivatives of the same electronic calculation/grid. Native and
    # mirrored DFT use different quadratures, so that is a separate error source.
    driver = _TDDFTScanner(molecular_reference.mol.topyscf(), 2, xc='lda', method='tda')
    coords = molecular_reference.mol.atom_coords()
    analytic = driver.evaluate(coords)[2][0, 1].reshape(-1, 3)
    driver.nac_method = 'overlap_fd'
    numerical = driver.evaluate(coords)[2][0, 1].reshape(-1, 3)
    numerical -= numerical.mean(axis=0)
    np.testing.assert_allclose(analytic, numerical, atol=2e-4, rtol=2e-3)


def test_embedded_tda_scanner_retains_point_charges():
    pytest.importorskip('pyscf')
    from pyqed.qchem import Molecule, RKS, embed_point_charges
    from pyqed.qchem.tddft import TDA
    mol = Molecule(atom='H 0 0 0; H 0 0 1.4', unit='bohr', basis='sto-3g')
    mol.build()
    embedded = embed_point_charges(RKS(mol, xc='lda'), [[1., 0., 3.]], [-.2]).run()
    td = TDA(embedded.mf).run(nstates=1)
    with pytest.raises(NotImplementedError, match='point-charge'):
        FewestSwitchesSurfaceHopping.from_method(td)
    td.nac_method = 'overlap_fd'
    dyn = FewestSwitchesSurfaceHopping.from_method(td)
    scanner = td._get_geometry_scanner()
    np.testing.assert_allclose(scanner.point_charge_coords, [[1., 0., 3.]])
    np.testing.assert_allclose(scanner.point_charges, [-.2])
    energy, gradient, coupling = dyn._evaluate(mol.atom_coords().ravel())
    np.testing.assert_allclose(energy[0], embedded.e_tot, atol=1e-9)
    assert np.all(np.isfinite(gradient))
    assert np.linalg.norm(coupling) > 1e-4


@pytest.mark.parametrize('options,constant', [({}, .1), ({'edc_constant': .4}, .4),
                                             ({'decoherence': 'none'}, None)])
def test_energy_based_decoherence(options, constant):
    energies = np.array([-.2, .1, .7])
    def point(position):
        return energies, np.zeros((3, 1)), np.zeros((3, 3, 1))

    initial = np.array([1j, 2., -1j])/np.sqrt(6.)
    dt = .23
    dyn = FewestSwitchesSurfaceHopping(point, 3, 1, mass=2., **options)
    dyn.sample(2, position=0., momentum=.6, amplitudes=initial, initial_state=[0, 2])
    dyn.run(dt=dt, nt=4)
    kinetic = .6**2/4
    for row, active in enumerate([0, 2]):
        expected = initial * np.exp(-4j*dt*energies)
        if constant is not None:
            expected *= np.exp(-4*dt*abs(energies-energies[active])/(1+constant/kinetic))
            inactive = np.arange(3) != active
            expected[active] *= np.sqrt(1-np.sum(abs(expected[inactive])**2))/abs(expected[active])
        np.testing.assert_allclose(dyn.amplitudes[row], expected, atol=1e-14)


@pytest.mark.parametrize('gap,accepted', [(-.05, True), (.2, False)])
def test_edc_uses_final_surface_and_kinetic_energy(gap, accepted):
    energies = np.array([0., gap])
    couplings = np.array([[[0.], [.2]], [[-.2], [0.]]])
    def point(position):
        return energies, np.zeros((2, 1)), couplings
    dyn = FewestSwitchesSurfaceHopping(point, 2, 1, mass=1.)
    dyn.sample(1, position=0., momentum=.5, initial_state=0, amplitudes=[1., 1.])
    from types import SimpleNamespace
    dyn._rngs = [SimpleNamespace(random=lambda: 0.)]
    dt = .1
    before, _ = dyn._propagate_amplitudes(dyn.amplitudes[0], energies, couplings @ [.5], dt, 0)
    dyn.run(dt, 1)
    assert dyn.hop_count == int(accepted)
    assert dyn.frustrated_hop_count == int(not accepted)
    inactive = 0 if accepted else 1
    kinetic = .125 - gap if accepted else .125
    expected = before[inactive] * np.exp(-dt*abs(gap)/(1+.1/kinetic))
    np.testing.assert_allclose(dyn.amplitudes[0, inactive], expected, atol=1e-14)
    np.testing.assert_allclose(np.linalg.norm(dyn.amplitudes), 1., atol=1e-14)


def test_edc_zero_kinetic_energy_gap_and_active_amplitude():
    dyn = FewestSwitchesSurfaceHopping(lambda _: None, 3, 1)
    c = np.array([[0., .6j, .8], [0., .6j, .8]], complex)
    energies = np.array([[0., 0., 1.], [0., 0., 1.]])
    dyn._apply_edc(c, energies, np.array([[0.], [1.]]), np.array([0, 0]), .3)
    np.testing.assert_allclose(c[0], [0., .6j, .8])
    assert c[1, 0].real > 0 and c[1, 1] == .6j
    np.testing.assert_allclose(np.linalg.norm(c, axis=1), 1., atol=1e-14)


def test_midpoint_propagates_with_average_endpoint_generators():
    from scipy.linalg import expm

    def surfaces(q):
        energies = np.array([q[0], 1.0 + q[0]**2])
        gradients = np.array([[1.], [2*q[0]]])
        nac = np.array([[0., q[0]], [-q[0], 0.]])[:, :, None]
        return energies, gradients, nac

    dyn = FewestSwitchesSurfaceHopping(surfaces, nstates=2, ndim=1, mass=2.,
                                       seed=3, decoherence='none')
    dyn.sample(1, position=0., momentum=2., initial_state=0)
    dt = 0.2
    dyn.run(dt, 1)
    velocity = 1. - dt/2.
    q = dt*(1. + velocity)/2.
    e0, _, _ = surfaces([0.])
    e1, _, d1 = surfaces([q])
    generator = -1j*np.diag((e0+e1)/2) - d1[:, :, 0]*velocity/2
    np.testing.assert_allclose(dyn.amplitudes[0], expm(dt*generator)[:, 0], atol=1e-13)
    np.testing.assert_allclose(dyn.positions, [[q]])
