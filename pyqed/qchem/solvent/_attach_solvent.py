'''
Attach ddCOSMO to SCF, MCSCF, and post-SCF methods.
'''

from copy import copy
import numpy as np


_registered_classes = {}
def make_class(bases, name=None, attrs=None):
    '''
    Construct a class

    .. code-block:: python

        class {name}(*bases):
            __dict__ = attrs
    '''
    _registered_classes
    if name is None:
        name = ''.join(getattr(x, '__name_mixin__', x.__name__) for x in bases)

    cls = _registered_classes.get((name, bases))
    if cls is None:
        if attrs is None:
            attrs = {}
        cls = type(name, bases, attrs)
        cls.__name_mixin__ = name
        _registered_classes[name, bases] = cls
    return cls

def set_class(obj, bases, name=None, attrs=None):
    '''Change the class of an object'''
    cls = make_class(bases, name, attrs)
    cls.__module__ = obj.__class__.__module__
    obj.__class__ = cls
    return obj



def _for_scf(mf, solvent_obj, dm=None):

    from pyqed.qchem.hf.rhf import RHF
    from pyqed.qchem.solvent.pcm import PCM
    '''Add solvent model to SCF (HF and DFT) method.

    Kwargs:
        dm : if given, solvent does not respond to the change of density
            matrix. A frozen ddCOSMO potential is added to the results.
    '''
    if isinstance(mf, _Solvation):
        mf.with_solvent = solvent_obj
        return mf

    if dm is not None:
        solvent_obj.e, solvent_obj.v = solvent_obj.kernel(dm)
        solvent_obj.frozen = True

    sol_mf = SCFWithSolvent(mf, solvent_obj)
    name = solvent_obj.__class__.__name__ + mf.__class__.__name__
    new_cls = set_class(sol_mf, (SCFWithSolvent, mf.__class__), name)
    return new_cls


# 1. A tag to label the derived method class
class _Solvation:
    pass



class SCFWithSolvent(_Solvation):

    _keys = {'with_solvent'}

    def __init__(self, mf, solvent):
        self.__dict__.update(mf.__dict__)
        self.with_solvent = solvent


    def get_veff(self, dm=None):
        if dm is None:
            dm = self.make_rdm1()

        vhf = super().get_veff(dm)

        with_solvent = self.with_solvent
        if not getattr(with_solvent, 'frozen', False):
            with_solvent.e, with_solvent.v = with_solvent.kernel(dm)

        veff = vhf + with_solvent.v

        self.vhf = vhf
        self._v_solvent = with_solvent.v
        self._e_solvent = with_solvent.e

        return veff


    def get_fock(self, dm=None):
        if dm is None:
            dm = self.make_rdm1()
        return self.get_hcore() + self.get_veff(dm)

    def energy_elec(self, dm=None):
        if dm is None:
            dm = self.make_rdm1()

        e_hf = super().energy_elec(dm)

        e_tot = e_hf + self._e_solvent

        return e_tot


def _copy_solvent_settings(target, source):
    for key in (
        "method",
        "vdw_scale",
        "r_probe",
        "radii_table",
        "lebedev_order",
        "max_memory",
        "verbose",
        "integral_backend",
    ):
        if hasattr(source, key):
            setattr(target, key, getattr(source, key))
    return target


def _for_tdscf(method, solvent_obj=None, dm=None, equilibrium_solvation=False):
    """
    Add PCM linear response to native TDA/TDDFT calculations.

    For vertical spectra the default is non-equilibrium solvation: the slow
    ground-state reaction field can be present in the SCF orbitals, while the
    TD response kernel uses a fast optical dielectric.
    """
    from pyqed.qchem.solvent.pcm import PCM

    if isinstance(method, _Solvation):
        if solvent_obj is not None:
            method.with_solvent = solvent_obj
        method.with_solvent.equilibrium_solvation = bool(equilibrium_solvation)
        return method

    reference = solvent_obj
    if reference is None:
        reference = getattr(getattr(method, "_scf", None), "with_solvent", None)

    if solvent_obj is None:
        solvent_obj = PCM(method.mol)
        if reference is not None:
            _copy_solvent_settings(solvent_obj, reference)

    solvent_obj.equilibrium_solvation = bool(equilibrium_solvation)
    if not solvent_obj.equilibrium_solvation:
        solvent_obj = PCM(method.mol)
        if reference is not None:
            _copy_solvent_settings(solvent_obj, reference)
        solvent_obj.eps = 1.78
        solvent_obj.equilibrium_solvation = False

    if dm is not None:
        solvent_obj.e, solvent_obj.v = solvent_obj.kernel(dm)
        solvent_obj.frozen = True

    sol_td = TDSCFWithSolvent(method, solvent_obj)
    name = solvent_obj.__class__.__name__ + method.__class__.__name__
    return set_class(sol_td, (TDSCFWithSolvent, method.__class__), name)


class TDSCFWithSolvent(_Solvation):
    _keys = {"with_solvent"}

    def __init__(self, method, solvent):
        self.__dict__.update(method.__dict__)
        self.with_solvent = solvent

    @property
    def equilibrium_solvation(self):
        return self.with_solvent.equilibrium_solvation

    @equilibrium_solvation.setter
    def equilibrium_solvation(self, value):
        self.with_solvent.equilibrium_solvation = bool(value)



def _for_casci(mc, solvent_obj, dm=None):

    from pyqed.qchem.mcscf.casci import CASCI
    from pyqed.qchem.solvent.pcm import PCM
    '''Add solvent model to CASCI method.

    Kwargs:
        dm : if given, solvent does not respond to the change of density
            matrix. A frozen ddCOSMO potential is added to the results.
    '''
    if isinstance(mc, _Solvation):
        mc.with_solvent = solvent_obj
        return mc

    if dm is not None:
        solvent_obj.e, solvent_obj.v = solvent_obj.kernel(dm)
        solvent_obj.frozen = True

    sol_mc = CASCIWithSolvent(mc, solvent_obj)
    name = solvent_obj.__class__.__name__ + mc.__class__.__name__
    new_cls = set_class(sol_mc, (CASCIWithSolvent, mc.__class__), name)
    return new_cls

class CASCIWithSolvent(_Solvation):
    _keys = {'with_solvent'}

    def __init__(self, mc, solvent):
        self.__dict__.update(mc.__dict__)
        self.with_solvent = solvent

    def get_hcore(self, mol=None):
        hcore = self.mf.get_hcore()

        # print('hcore with_solvent.v', self.with_solvent.v)
        if self.with_solvent.v is not None:
            hcore = hcore + self.with_solvent.v
            print('add solvent.v to hcore')
        return hcore

    def _run_with_solvent_hcore(self, *args, **kwargs):
        """
        Run the underlying CASCI solver with the current PCM potential in hcore.

        CASCI builds its active-space Hamiltonian from ``self.mf.get_hcore()``,
        not from this wrapper's ``get_hcore`` method.  Temporarily patching the
        mean-field hcore keeps the solvent potential on the intended code path
        without permanently mutating the reference object.
        """
        mf = self.mf
        old_get_hcore = mf.get_hcore

        def get_hcore_with_solvent(*hcore_args, **hcore_kwargs):
            hcore = old_get_hcore(*hcore_args, **hcore_kwargs)
            if self.with_solvent.v is not None:
                return hcore + self.with_solvent.v
            return hcore

        mf.get_hcore = get_hcore_with_solvent
        try:
            return super(CASCIWithSolvent, self).run(*args, **kwargs)
        finally:
            mf.get_hcore = old_get_hcore

    def run(self, nstates=1, max_cycle=None, **kwargs):
        """
        Frozen PCM uses the field and offset from the supplied density.
        Otherwise, update PCM from the selected root or state average and
        apply the same solvent energy correction to every root.
        """
        with_solvent = self.with_solvent
        if with_solvent.frozen:
            field, shift = with_solvent._frozen_reference()
            self._run_with_solvent_hcore(nstates=nstates, **kwargs)
            self.e_tot[:] += shift
            self.pcm_reference_field = (field, shift)
            return self

        def _dm_mo_for_state(istate):
            # 1) CASSCF：直接用 self.dm1（由 CASSCF.run 保存）
            if hasattr(self, "dm1") and self.dm1 is not None:
                dm1 = self.dm1
                # dm1 可能是：
                # - 单态：ndarray (ncore+ncas, ncore+ncas)
                # - 多态：list/tuple，每个 state 一个 ndarray
                if isinstance(dm1, (list, tuple)):
                    # print('dm1', dm1[istate])
                    return dm1[istate]
                else:
                    # 单态时忽略 istate
                    return dm1

            # 2) CASCI：走原逻辑
            rdm1 =  self.make_rdm1(istate, with_core=True, with_vir=True)
            # print('rdm1', rdm1)
            return rdm1

        def _dm_ao_for_state(istate):
            dm_mo = _dm_mo_for_state(istate)

            C = self.mo_coeff
            ncore, ncas = self.ncore, self.ncas
            # C_act = C[:, :ncore+ncas]
            # print('test orthogonal')
            # S = self.mf.mol.overlap
            # print(C.conj().T @ S @ C)
            dm_ao = C @ dm_mo @ C.conj().T
            # print('pyqed dm_ao', dm_ao)
            return dm_ao

        def _density_weights():
            weights = getattr(with_solvent, "state_weights", None)
            if weights is not None:
                weights = np.asarray(weights, dtype=float)
                if weights.ndim != 1 or weights.size != nstates:
                    raise ValueError(
                        "PCM state_weights must be a one-dimensional array with "
                        "length equal to nstates."
                    )
                if np.any(weights < 0.0):
                    raise ValueError("PCM state_weights must be non-negative.")
                total = float(np.sum(weights))
                if total <= 0.0:
                    raise ValueError("PCM state_weights must contain at least one positive weight.")
                return weights / total

            if getattr(with_solvent, "state_average", False):
                return np.full(nstates, 1.0 / nstates)

            state_id = int(with_solvent.state_id)
            if state_id < 0 or state_id >= nstates:
                raise IndexError("PCM state_id is out of range for the requested nstates.")
            weights = np.zeros(nstates)
            weights[state_id] = 1.0
            return weights

        def _selected_dm_ao():
            weights = _density_weights()
            dm_ao = None
            for istate, weight in enumerate(weights):
                if weight == 0.0:
                    continue
                state_dm = _dm_ao_for_state(istate)
                dm_ao = weight * state_dm if dm_ao is None else dm_ao + weight * state_dm
            return dm_ao, weights

        if max_cycle is None:
            max_cycle = with_solvent.max_cycle

        # Self-consistent solvent cycles
        self.converged = False
        e_last = None

        for cycle in range(max_cycle):

            density_weights = _density_weights()
            if getattr(with_solvent, "state_weights", None) is not None:
                density_label = f"state_weights={density_weights}"
            elif getattr(with_solvent, "state_average", False):
                density_label = "state_average=True"
            else:
                density_label = f"state_id={with_solvent.state_id}"

            print(f"\n[Solvent cycle {cycle}]  (track {density_label})")
            print('solv ener1', with_solvent.e)

            # 1) CASCI with current solvent potential inside get_hcore()
            self._run_with_solvent_hcore(nstates=nstates, **kwargs)

            # 2) selected AO density: state-specific or state-averaged
            dm_ao, density_weights = _selected_dm_ao()

            # 3) double counting correction using OLD ws.e/ws.v (from previous cycle)
            #    (This matches the structure in PySCF: CASCI step uses current v in hcore,
            #     then add (e - Tr(vD)) for that same v and D.)
            if with_solvent.e is not None:
                edup = np.einsum('ij,ji->', with_solvent.v, dm_ao)
                self.e_tot[:] += with_solvent.e - edup

            with_solvent.kernel(dm_ao)
            # 5) convergence check on total energies (all roots)
            e_new = np.array(self.e_tot, copy=True)

            for i in range(nstates):
                if e_last is None:
                    print(f"E(CASCI+PCM) state {i} = {e_new[i]:.12f}")
                else:
                    print(
                        f"E(CASCI+PCM) state {i} = {e_new[i]:.12f}  "
                        f"dE = {(e_new[i] - e_last[i]):.3e}"
                    )

            if e_last is not None and np.max(np.abs(e_new - e_last)) < with_solvent.conv_tol:
                self.converged = True
                break

            e_last = e_new

        print("CASCI + PCM converged" if self.converged else "CASCI + PCM NOT converged")
        return self





def _for_casscf(mc, solvent_obj, dm=None):
    '''Add solvent model to CASSCF method.

    Kwargs:
        dm : if given, solvent does not respond to the change of density
            matrix. A frozen ddCOSMO potential is added to the results.
    '''
    if isinstance(mc, _Solvation):
        mc.with_solvent = solvent_obj
        return mc

    if dm is not None:
        solvent_obj.e, solvent_obj.v = solvent_obj.kernel(dm)
        solvent_obj.frozen = True

    sol_cas = CASSCFWithSolvent(mc, solvent_obj)
    name = solvent_obj.__class__.__name__ + mc.__class__.__name__
    return set_class(sol_cas, (CASSCFWithSolvent, mc.__class__), name)



class CASSCFWithSolvent(_Solvation):
    _keys = {'with_solvent'}

    def __init__(self, mc, solvent):
        self.__dict__.update(mc.__dict__)
        self.with_solvent = solvent

    def run(self, *args, **kwargs):
        """Update matching SA reaction fields between full-CI macroiterations."""
        from pyqed.qchem.mcscf.casscf import PulayDIIS, SecondOrderCASSCF
        ws = self.with_solvent
        reference = self.mf
        frozen_reference = ws._frozen_reference() if ws.frozen else None
        coupled = (not ws.frozen and isinstance(self, SecondOrderCASSCF)
                   and self.weights is not None and ws.state_weights is None
                   and not ws.state_average and self.micro_ci_mode == "full"
                   and self.coupling == "qn" and ws.max_cycle > 1)
        mixer = PulayDIIS(max_space=5)
        updates = 0
        for _ in range(1 if ws.frozen else ws.max_cycle):
            field = ws.v
            embedded = copy(reference)
            if coupled:
                def update_field(c, ci):
                    nonlocal field, updates
                    if updates >= ws.max_cycle:
                        return np.inf, False
                    ncore = ci.ncore
                    active_dm = sum(w * ci.make_rdm1(i)
                                    for i, w in enumerate(self.weights) if w)
                    core = c[:, :ncore]
                    active = c[:, ncore:ncore + self.ncas]
                    dm = 2 * core @ core.conj().T + active @ active_dm @ active.conj().T
                    ws.kernel(dm)
                    updates += 1
                    residual = float(np.max(np.abs(ws.v if field is None else ws.v - field)))
                    changed = (field is None or residual >= ws.conv_tol) and updates < ws.max_cycle
                    if changed:
                        field = ws.v if field is None else mixer.update(ws.v, ws.v - field)
                    return residual, changed

                embedded._initialize_macro_field = field is None
                embedded._update_macro_field = update_field
            if field is not None or coupled:
                def get_hcore():
                    h = reference.get_hcore()
                    return h if field is None else h + field

                def get_hcore_mo(mo_coeff=None):
                    c = reference.mo_coeff if mo_coeff is None else mo_coeff
                    h = reference.get_hcore_mo(c)
                    return h if field is None else h + c.conj().T @ field @ c

                embedded.get_hcore = get_hcore
                embedded.get_hcore_mo = get_hcore_mo

            self.mf = embedded
            try:
                super().run(*args, **kwargs)
            finally:
                self.mf = reference

            if frozen_reference is not None:
                _, shift = frozen_reference
                self.e_tot = self.casci.e_tot = np.asarray(self.e_tot) + shift
                self.pcm_reference_field = frozen_reference
                return self

            weights = ws.state_weights
            if weights is None:
                weights = np.ones(len(self.e_tot)) if ws.state_average else self.weights
            if weights is None:
                weights = np.zeros(len(self.e_tot))
                weights[ws.state_id] = 1.0
            weights = np.asarray(weights, dtype=float)
            if (weights.ndim != 1 or len(weights) > len(self.e_tot) or
                    not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0):
                raise ValueError("Invalid PCM state weights for the CASSCF roots")
            dm = sum(w * self.make_rdm1(i, with_core=True, with_vir=True)
                     for i, w in enumerate(weights / weights.sum()) if w)
            c = self.mo_coeff
            dm = c @ dm @ c.conj().T
            ws.e, ws.v = ws.kernel(dm)
            if field is not None:
                shift = float(ws.e - np.einsum('ij,ji->', field, dm).real)
                self.e_tot = self.casci.e_tot = np.asarray(self.e_tot) + shift
                self.pcm_reference_field = (field.copy(), shift)
            if field is not None and np.max(np.abs(ws.v - field)) < ws.conv_tol:
                return self
            if coupled and updates >= ws.max_cycle:
                break

            # The converged orbitals and CI vectors use the same active-space gauge.
            if len(args) <= 2 and kwargs.get('active_orbitals') is None:
                kwargs = dict(kwargs, mo_coeff=self.mo_coeff, ci0=self.ci)

        self.converged = False
        return self
