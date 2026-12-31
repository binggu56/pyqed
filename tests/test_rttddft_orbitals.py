import numpy as np
import pytest
from pyqed.qchem import Molecule, RKS, RTTDDFT
from pyqed.qchem.dft import AOGrid
from pyqed.qchem.ri_exchange import OccupiedRI
from pyqed.qchem.basis import PackedRIFactors, contract_jk_ri
from pyqed.qchem.rttdhf import gaussian_pulse


@pytest.mark.parametrize('packed',[False,True])
@pytest.mark.parametrize('budget',[0, 1000, 100000])
def test_occupied_exchange_and_bounded_cache(packed,budget):
    rng=np.random.default_rng(14)
    factors=rng.normal(size=(11,7,7)); factors+=factors.transpose(0,2,1)
    c=rng.normal(size=(7,3))+1j*rng.normal(size=(7,3))
    source=PackedRIFactors(factors[:,*np.tril_indices(7)],7) if packed else factors
    builder=OccupiedRI(source,7,cache_bytes=budget,block_bytes=3*7*7*8)
    for coeff in (c,c*.7+0.1j):
        ref=contract_jk_ri(source,2*coeff@coeff.conj().T,7)
        for actual,expected in zip(builder.get_jk(coeff),ref):
            np.testing.assert_allclose(actual,expected,atol=1e-10,rtol=1e-12)
        assert builder.cache_bytes<=budget
    assert (builder.cache_hits>0)==(budget>=3*7*7*8 or budget>=2*7*7*8)


@pytest.fixture
def mf():
    mol=Molecule(atom='Li 0 0 0; H .2 .1 3',unit='bohr',basis='sto-3g').build(
        eri='ri',auxbasis='def2-universal-jkfit',options={'ri_cache':False})
    return RKS(mol,xc='b3lyp',grid=AOGrid.atom_centered(mol,n_radial=12,n_angular=50,with_grad=True)).run(conv_tol=1e-12)


@pytest.mark.parametrize('budget',[0, 64*1024**2])
def test_orbitals_match_density_with_field_and_kick(mf,budget):
    pulse=gaussian_pulse(.02,.3,.12,omega=.4,polarization=(0,0,1))
    params=dict(dt=.04,nsteps=20,field=pulse,kick={'strength':.01,'axis':'x'})
    density=RTTDDFT(mf).run(**params,representation='density')
    rt=RTTDDFT(mf).run(**params,ri_cache_bytes=budget)
    np.testing.assert_allclose(rt.dms,density.dms,atol=2e-11,rtol=0)
    np.testing.assert_allclose(rt.energies,density.energies,atol=2e-11,rtol=0)
    np.testing.assert_allclose(rt.orbitals.conj().T@rt.overlap@rt.orbitals,np.eye(mf.mol.nelec//2),atol=1e-12)
    assert rt.ri_exchange.cache_bytes<=budget
    previous=rt.ri_exchange
    rt.run(dt=.04,nsteps=2,dm0=rt.dm,store_dm=False)
    assert rt.ri_exchange is not previous
    assert rt.dms is None


def test_orbital_restart_and_reject_fractional(mf):
    whole=RTTDDFT(mf).run(dt=.04,nsteps=10,kick={'strength':.01,'axis':'z'})
    half=RTTDDFT(mf).run(dt=.04,nsteps=5,kick={'strength':.01,'axis':'z'})
    half.run(dt=.04,nsteps=5,dm0=half.dm,t0=.2)
    np.testing.assert_allclose(whole.dm,half.dm,atol=1e-12)
    with pytest.raises(ValueError,match='projector'):
        RTTDDFT(mf).run(dt=.04,nsteps=2,dm0=.9*mf.dm)


@pytest.mark.parametrize('representation',['dense','cd'])
@pytest.mark.parametrize('xc',['svwn','b3lyp'])
def test_orbital_equivalence_across_functionals_and_integrals(representation,xc):
    mol=Molecule(atom='H 0 0 0; H .1 .2 1.5',unit='bohr',basis='sto-3g').build(eri=representation)
    mf=RKS(mol,xc=xc,grid=AOGrid.atom_centered(mol,n_radial=12,n_angular=50,with_grad=True)).run()
    options=dict(dt=.1,nsteps=6,kick={'strength':.02,'axis':'z'})
    orbital=RTTDDFT(mf).run(**options)
    density=RTTDDFT(mf).run(**options,representation='density')
    np.testing.assert_allclose(orbital.dms,density.dms,atol=1e-12)


def test_empty_run_and_invalid_mode(mf):
    rt=RTTDDFT(mf).run(dt=.1,nsteps=0,store_dm=False)
    np.testing.assert_allclose(rt.dm,mf.dm,atol=1e-12)
    with pytest.raises(ValueError,match='representation'):
        rt.run(dt=.1,nsteps=1,representation='unknown')



def test_switching_to_density_clears_orbital_diagnostics(mf):
    rt=RTTDDFT(mf).run(dt=.1,nsteps=1)
    rt.run(dt=.1,nsteps=1,representation='density')
    assert rt.orbitals is None and rt.ri_exchange is None
    assert rt.electron_counts is None and rt.orthogonality_errors is None
    with pytest.raises(ValueError,match='positive'):
        rt.run(dt=float('nan'),nsteps=1)



def test_occupied_ri_rejects_complex_factors():
    with pytest.raises(ValueError,match='real factors'):
        OccupiedRI(np.ones((3,2,2),complex),2)


@pytest.mark.parametrize('gradients', [False, True])
def test_occupied_grid_matches_density(gradients):
    from pyqed.qchem.dft.grid import occupied_density_on_grid, density_and_gradient_on_grid
    rng = np.random.default_rng(78)
    ao = rng.normal(size=(2100, 9))
    ag = rng.normal(size=(3, 2100, 9)) if gradients else None
    c = rng.normal(size=(9, 3))+1j*rng.normal(size=(9, 3))
    actual = occupied_density_on_grid(c, ao, ag)
    reference = density_and_gradient_on_grid(2*c@c.conj().T, ao, ag)
    np.testing.assert_allclose(actual[0], reference[0], atol=1e-11)
    if gradients:
        np.testing.assert_allclose(actual[1], reference[1], atol=1e-11)


def test_adaptive_refinement_and_rejection(mf):
    params = dict(field=gaussian_pulse(.05,.5,.2,omega=2,polarization=(0,0,1)),
                  kick={'strength':.05,'axis':'x'})
    ref = RTTDDFT(mf).run(.002, 500, **params)
    errors = []
    for tol in (1e-5,1e-7):
        rt = RTTDDFT(mf).run_adaptive(1., .5, tol=tol, store_dm=True, **params)
        errors.append(np.linalg.norm(rt.dm-ref.dm))
        assert rt.success and rt.times[-1] == 1.
        assert rt.rejected_steps > 0
        assert max(rt.local_errors) <= tol
        assert max(rt.orthogonality_errors) < 1e-12
        np.testing.assert_allclose(rt.dms[-1], rt.dm)
    assert errors[1] < errors[0]/5
    with pytest.raises(RuntimeError, match='dt_min'):
        rt.run_adaptive(1., .5, dt_min=.5, tol=1e-15, **params)
    assert not rt.success and len(rt.times) == 1
    with pytest.raises(ValueError, match='Invalid adaptive'):
        rt.run_adaptive(1., .5, tol=-1)


def test_adaptive_restart_empty_and_trial_limit(mf):
    rt = RTTDDFT(mf).run_adaptive(0., .1)
    assert rt.success and len(rt.times) == 1 and rt.dms is None
    rt.run_adaptive(.2, .1, max_trials=2)
    assert rt.success and rt.times[-1] == .2
    saved = rt.dm.copy()
    rt.run_adaptive(.3, .1, t0=.2, dm0=saved)
    assert rt.success and rt.times[0] == .2
    with pytest.raises(RuntimeError, match='trial limit'):
        rt.run_adaptive(1., .1, max_trials=1)
    assert not rt.success and rt.times[-1] == .1
