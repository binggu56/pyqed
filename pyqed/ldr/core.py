"""Unified locally diabatic representation solver."""

from __future__ import annotations

from pyqed.parallel import resolve_workers

import copy
from concurrent.futures import ProcessPoolExecutor, as_completed
import os

import numpy as np
import scipy.linalg
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from scipy.optimize import linear_sum_assignment

from pyqed.dvr import DVR

from . import keo as keo_tools
from . import kinetic as kinetic_tools
from . import overlap as overlap_tools
from .coord import Coord


_LDR_ELECTRONIC_SCANNER = None
_LDR_ELECTRONIC_DRIVER = None


def _set_worker_thread_limits(worker_threads):
    if worker_threads is None:
        return
    worker_threads = int(worker_threads)
    if worker_threads < 1:
        raise ValueError("worker_threads must be >= 1")
    value = str(worker_threads)
    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = value


def _uses_point_driver(electronic):
    return (not callable(getattr(electronic, "as_scanner", None))
            and callable(getattr(electronic, "point", None))
            and callable(getattr(electronic, "overlap", None)))


def _state_indices(electronic, states=None, default=None):
    """Resolve ordered roots for charted and molecular-grid LDR scans."""
    if states is None:
        states = getattr(electronic, "state_indices", None)
    if states is None:
        count = getattr(electronic, "nstates", None)
        if count is None:
            count = default
        if count is None:
            raise ValueError("states must be provided for an electronic driver")
        states = range(int(count))
    ids = tuple(states)
    if not ids or any(isinstance(i, (bool, np.bool_)) or
                      not isinstance(i, (int, np.integer)) or i < 0 for i in ids):
        raise ValueError("states must contain nonnegative electronic-state indices")
    if len(set(ids)) != len(ids):
        raise ValueError("states must not contain duplicates")
    return tuple(map(int, ids))


def _ec_training(source, ec, tol, training):
    """Validate driver-based training once, including single-use geometry iterators."""
    if not isinstance(ec, (bool, np.bool_)):
        raise TypeError("ec must be a boolean")
    if not ec:
        if training is not None:
            raise ValueError("training requires ec=True and a CASCI or QCDMRG driver")
        return None, None

    from pyqed.qchem._ec_molecular import validate_ec_template

    validate_ec_template(source)
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("ec_tol must be finite and positive")
    if training is not None:
        training = tuple(training)
        if not training:
            raise ValueError("training must contain at least one geometry")
    return source, training


def _fit_grid_ec(source, shape, geometry, nroots, tol, training=None):
    from pyqed.qchem._ec_molecular import fit_ec_probes
    from .ttfit import coordinate_fiber_points

    if training is not None:
        from pyqed.qchem.ec import EC

        samples = tuple(training)
        ec = EC(source).fit(samples, states=range(nroots))
        if ec.rank < nroots:
            raise ValueError("EC compression dropped a requested training root")
        return ec, dict(nroots=nroots, rank=ec.rank, n_training=len(samples),
                        training_indices=(), probe_residuals={}, max_residual=None,
                        tol=None, adaptive=False)

    indices = coordinate_fiber_points(shape, points_per_axis=2) if shape else ((),)
    corners = ((0,) * len(shape), tuple(n - 1 for n in shape))
    probes = {i: geometry(i) for i in dict.fromkeys(indices + corners)}
    return fit_ec_probes(source, probes, nroots, tol)


def _scanner_for(electronic, nroots):
    if _uses_point_driver(electronic):
        return electronic.point
    return electronic.as_scanner(nstates=int(nroots))


def _init_electronic_worker(electronic, nroots, worker_threads):
    global _LDR_ELECTRONIC_SCANNER, _LDR_ELECTRONIC_DRIVER
    from pyqed.parallel import num_workers

    _set_worker_thread_limits(worker_threads)
    if worker_threads is not None:
        num_workers(int(worker_threads))
    _LDR_ELECTRONIC_DRIVER = electronic
    if worker_threads is not None and hasattr(electronic, "direct_ci_workers"):
        electronic.direct_ci_workers = int(worker_threads)
    _LDR_ELECTRONIC_SCANNER = _scanner_for(electronic, nroots)


def _scan_ec_links(task):
    """Reconstruct selected MPSs from compact points inside the scan worker."""
    states, edges = task
    driver = _LDR_ELECTRONIC_DRIVER
    frames = {}

    def selected(point):
        key = id(point)
        if key not in frames:
            frames[key] = driver.overlap_frame(point, states)
        return frames[key]

    return [(key, driver.link(selected(a), selected(b))) for key, a, b in edges]


def _scan_electronic_worker(tasks):
    if _LDR_ELECTRONIC_SCANNER is None:
        raise RuntimeError("electronic LDR worker was not initialized")
    output = []
    for index, geometry in tasks:
        if isinstance(geometry, (list, tuple, np.ndarray)):
            geometry = np.asarray(geometry, dtype=float)
        result = _LDR_ELECTRONIC_SCANNER(geometry)
        frame = getattr(result, "frame", None)
        frame = frame() if callable(frame) else result
        energies = np.asarray(getattr(result, "e_tot", getattr(result, "energies", None)), dtype=float)
        output.append((index, frame, energies))
    return output


def _toeplitz_descriptor(value):
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        return None
    column, row = (np.asarray(part) for part in value)
    if column.ndim != 1 or row.ndim != 1 or column.shape != row.shape:
        return None
    return column, row


def _sine_descriptor(value):
    if not isinstance(value, dict):
        return None
    if value.get("kind") != "sine-toeplitz-hankel":
        return None
    column = np.asarray(value.get("column"))
    row = np.asarray(value.get("row"))
    hankel = np.asarray(value.get("hankel"))
    if column.ndim != 1 or row.shape != column.shape:
        return None
    if hankel.shape != (2 * column.size - 1,):
        return None
    return column, row, hankel


def _kinetic_size(value):
    descriptor = _toeplitz_descriptor(value)
    if descriptor is not None:
        return descriptor[0].size
    descriptor = _sine_descriptor(value)
    if descriptor is not None:
        return descriptor[0].size
    shape = np.shape(value)
    return shape[0] if len(shape) == 2 and shape[0] == shape[1] else None


def _kinetic_trace(value):
    descriptor = _toeplitz_descriptor(value)
    if descriptor is not None:
        return descriptor[0].size * descriptor[0][0]
    descriptor = _sine_descriptor(value)
    if descriptor is not None:
        column, _, hankel = descriptor
        indices = np.arange(column.size)
        return column.size * column[0] + np.sum(hankel[2 * indices])
    if sp.issparse(value):
        return np.sum(value.diagonal())
    return np.trace(np.asarray(value))


class LDR:
    """N-dimensional, multi-state LDR dynamics on a product DVR.

    The nuclear coordinates come from a product DVR. With nearest-neighbor
    links, structured axis descriptors drive the prefix-FFT backend without
    constructing the global product-grid kinetic matrix. ``keo`` owns the
    backend-independent nuclear kinetic specification; its default is a lazy
    product-coordinate KEO, while curvilinear calculations can supply
    :func:`pyqed.ldr.keo.podolsky`. Local electronic frames are represented by
    either full overlaps or links. An ab initio calculation can be attached as
    ``LDR(mc, grid=grid, states=(...))`` when the grid carries its chart.
    For an independent grid supply ``coord=Coord(to_cartesian=geometry,
    bounds=...)``. By default ``build()`` retains nearest-neighbor links.
    Use ``overlap_mode="full"`` for direct pairwise overlaps, or
    ``overlap_mode="none"`` to retain only the scan and root assignments.

    With ``ec=True``, fit eigenvector continuation on the first scan using
    spin-adapted CASCI or finite spatial SU(2) QCDMRG at fixed orbitals.
    This adapts Frame et al., PRL 121, 032501 (2018),
    doi:10.1103/PhysRevLett.121.032501, with projected RHF or ROHF (CASCI)
    orbitals and greedy enrichment on sparse grid probes. ``ec_tol`` is
    a probe residual tolerance in hartree, with no global error guarantee.
    See ``ec_info`` for the training indices and final probe residuals.
    A fitted DMRG EC model automatically reconstructs its Ritz states in
    ``mps_frames`` before contracting exact physical overlaps.
    Supply ``training`` with Cartesian geometries in bohr to fit only those
    samples. The first sets the orbital reference. Omit it for adaptive probes.
    With a fitted EC, omitted ``states`` inherit the ordered indices from fit().
    """

    def __init__(
        self,
        source,
        nstates=None,
        *,
        grid=None,
        coord=None,
        states=None,
        ec=False,
        ec_tol=1.e-4,
        training=None,
        keo=None,
        kinetic=None,
        energies=None,
        overlap=None,
        overlaps=None,
        links=None,
        average_paths=False,
        electronic=None,
        scan_provider=None,
        overlap_mode="auto",
        kinetic_backend="auto",
    ):
        ec_source = electronic if isinstance(source, DVR) and scan_provider is not None else source
        self.mps_frames = self._overlap_frames = None
        self._ec_source, self.training = _ec_training(ec_source, ec, ec_tol, training)
        self.ec_tol = ec_tol
        self.ec_info = None
        if isinstance(source, DVR):
            if grid is not None or coord is not None or (states is not None and scan_provider is None):
                raise ValueError(
                    "grid, coord, and states are only valid when the first "
                    "argument is an electronic driver"
                )
            dvr = source
            coord = getattr(dvr, "coord", None)
            if coord is None:
                coord = Coord(bounds=tuple(
                    (float(np.min(axis)), float(np.max(axis))) for axis in dvr.x
                ))
            if nstates is None:
                raise TypeError("nstates is required with a precomputed DVR")
            state_indices = None if states is None else _state_indices(electronic, states)
            if state_indices is not None and len(state_indices) != nstates:
                raise ValueError("nstates must match the number of selected roots")
        else:
            if electronic is not None:
                raise ValueError(
                    "provide the electronic driver as the first argument, not "
                    "also as electronic="
                )
            if nstates is not None:
                raise TypeError(
                    "do not pass nstates with an electronic driver; use states="
                )
            electronic = source
            if grid is None:
                raise ValueError("an electronic LDR calculation requires grid")
            if not isinstance(grid, DVR):
                raise TypeError("grid must be a pyqed.dvr.DVR product grid")
            dvr = grid
            if getattr(dvr, "coord", None) is not None:
                if coord is not None:
                    raise ValueError("grid already carries a coordinate chart. Omit coord")
                coord = dvr.coord
            state_indices = _state_indices(electronic, states)
            nstates = len(state_indices)

        if callable(getattr(coord, "on_grid", None)):
            coord = coord.on_grid(dvr)
        if not isinstance(coord, Coord):
            raise TypeError("coord must be a pyqed.ldr.Coord or NormalModes")
        if not isinstance(source, DVR) and coord.to_cartesian is None:
            raise ValueError("electronic LDR coordinates need to_cartesian")
        coord.validate_grid(dvr)
        self.coord = coord
        self.dvr = dvr
        self.nstates = int(nstates)
        if self.nstates <= 0:
            raise ValueError("nstates must be positive")
        kinetic_backend = str(kinetic_backend).lower().replace("_", "-")
        if kinetic_backend not in {"auto", "generic", "prefix-fft"}:
            raise ValueError(
                "kinetic_backend must be 'auto', 'generic', or 'prefix-fft'"
            )
        if overlap is not None and overlaps is not None:
            raise ValueError("provide overlap or overlaps, not both")
        if overlap is not None and links is not None:
            raise ValueError("provide overlap or links, not both")
        if overlaps is not None and links is not None:
            raise ValueError("provide overlaps or links, not both")
        if overlap is not None:
            overlaps = overlap

        self.shape = dvr.shape
        self.ndim = dvr.ndim
        self.grid_periodic_axes = tuple(getattr(dvr, "periodic_axes", ()))
        self.periodic_axes = ()
        self.x = dvr.x
        self.points = dvr.points
        self.ngrid = dvr.size
        self.size = self.ngrid * self.nstates
        if keo is not None and kinetic is not None:
            raise ValueError("provide keo or kinetic, not both")
        self.axis_kinetics = None
        self._keo_spec = None
        if keo is None and kinetic is None:
            axis_kinetics = []
            for dvr_axis in dvr.axes:
                axis_descriptor = getattr(dvr_axis, "kinetic_descriptor", None)
                if axis_descriptor is None:
                    axis_descriptor = getattr(dvr_axis, "kinetic_toeplitz", None)
                axis_kinetics.append(
                    axis_descriptor()
                    if axis_descriptor is not None
                    else np.asarray(dvr_axis.t())
                )
            self.axis_kinetics = tuple(axis_kinetics)
            if dvr.ndim == 1:
                kinetic = self.axis_kinetics[0]
            self.keo = keo_tools.product(dvr.axes)
        elif keo is None:
            self.keo = keo_tools.matrix(kinetic)
        else:
            bind = getattr(keo, "bind", None)
            if callable(bind) and getattr(keo, "shape", None) is None:
                self._keo_spec = keo
                self.keo = None
            elif callable(bind):
                keo = bind(
                    coord,
                    grid=dvr,
                    molecule=getattr(electronic, "mol", None),
                )
            if self._keo_spec is None:
                self.keo = keo
                self._validate_keo_shape(keo)
                if isinstance(keo, keo_tools.Matrix):
                    kinetic = keo.matrix
        self.kinetic = kinetic
        if self.kinetic is None and self.axis_kinetics is not None:
            axis_sizes = tuple(map(_kinetic_size, self.axis_kinetics))
            if axis_sizes != self.shape:
                raise ValueError(
                    f"axis kinetic sizes {axis_sizes} != grid shape {self.shape}"
                )
        elif self.kinetic is not None:
            kinetic_size = _kinetic_size(self.kinetic)
            kinetic_shape = (
                (kinetic_size, kinetic_size)
                if kinetic_size is not None
                else np.shape(self.kinetic)
            )
            if kinetic_shape != (self.ngrid, self.ngrid):
                raise ValueError(
                    f"kinetic shape {kinetic_shape} != "
                    f"{(self.ngrid, self.ngrid)}"
                )

        self.average_paths = bool(average_paths)
        overlap_mode = str(overlap_mode).lower().replace("_", "-")
        if overlap_mode not in {"auto", "links", "full", "none"}:
            raise ValueError(
                "overlap_mode must be 'auto', 'links', 'full', or 'none'"
            )
        self.electronic = electronic
        self.scan_provider = scan_provider
        self.state_indices = state_indices
        self.overlap_mode = overlap_mode
        self.kinetic_backend = kinetic_backend
        self.kinetic_info = {"backend": "unbuilt"}
        self._kinetic_operators = {}
        self._kinetic_operator_info = {}
        self.overlaps = None
        self.links = None
        self.energies = energies
        self.electronic_data = None
        self.frames = None
        self.root_indices = None
        self.raw_energies = None
        self.energy_offset = 0.0
        self._electronic_scanner = None
        self.set_overlaps(overlaps=overlaps, links=links)

        self.state = None
        self.states = None
        self.times = None
        self.norm = None
        self.energy = None
        self.history = None
        self.density = None
        self.success = None
        self.message = None

    def _validate_keo_shape(self, keo):
        keo_shape = getattr(keo, "shape", None)
        if keo_shape is None:
            raise TypeError("keo must expose its global nuclear shape")
        if tuple(keo_shape) != (self.ngrid, self.ngrid):
            raise ValueError(
                f"keo shape {tuple(keo_shape)} != {(self.ngrid, self.ngrid)}"
            )

    def _bind_keo(self):
        if self._keo_spec is None:
            return self.keo
        self.keo = self._keo_spec.bind(
            self.coord,
            grid=self.dvr,
            molecule=getattr(self.electronic, "mol", None),
        )
        self._validate_keo_shape(self.keo)
        self._keo_spec = None
        return self.keo

    @staticmethod
    def _electronic_frame(result):
        frame = getattr(result, "frame", None)
        return frame() if callable(frame) else result

    @staticmethod
    def _frame_overlap(left, right):
        overlap = getattr(left, "overlap", None)
        if not callable(overlap):
            raise TypeError(
                "electronic frames must provide overlap(other)"
            )
        return np.asarray(overlap(right), dtype=complex)

    def _point_geometry(self, index, template_mol=None):
        coordinates = np.asarray(
            [self.x[axis][index[axis]] for axis in range(self.ndim)],
            dtype=float,
        )
        value = self.coord.cartesian(coordinates)
        if template_mol is None or not isinstance(value, (list, tuple, np.ndarray)):
            return value
        cartesian = np.asarray(value, dtype=float)
        if cartesian.shape != (template_mol.natom, 3):
            return value
        mol = copy.deepcopy(template_mol)
        mol.set_geom(cartesian)
        mol.build()
        return mol

    def _needs_ec_fit(self, nroots):
        return (self.ec_info is None or self.ec_info["nroots"] != nroots
                or (self.training is None and self.ec_info["tol"] != self.ec_tol))

    def _scan_electronic(
        self,
        *,
        nroots=None,
        n_workers=None,
        worker_threads=1,
        progress=False,
    ):
        n_workers = resolve_workers(n_workers)
        n_workers = 1 if n_workers is None else int(n_workers)
        if n_workers < 1:
            raise ValueError("n_workers must be >= 1")
        _set_worker_thread_limits(worker_threads)
        requested = max(self.state_indices) + 1
        automatic = self._ec_source is not None
        point_driver = automatic or _uses_point_driver(self.electronic)
        if automatic:
            existing_energies = None
        elif point_driver:
            reference = self.electronic.point(self.electronic.mol)
            existing_energies = reference.energies
        else:
            existing_energies = getattr(self.electronic, "e_tot", None)
        available = (
            None
            if existing_energies is None
            else int(np.asarray(existing_energies).size)
        )
        if nroots is None:
            nroots = requested if automatic else (
                getattr(self.electronic, "nstates", None) or available or requested
            )
        nroots = int(nroots)
        if nroots < requested:
            raise ValueError(
                f"nroots={nroots} does not include requested state "
                f"{max(self.state_indices)}"
            )

        if automatic:
            if self._needs_ec_fit(nroots):
                self.electronic, self.ec_info = _fit_grid_ec(
                    self._ec_source, self.shape, self._point_geometry, nroots, self.ec_tol,
                    self.training
                )
            reference = self.electronic.point(self.electronic.mol)
        elif point_driver:
            if nroots > available:
                raise ValueError("Requested more roots than the electronic model supplies")
        elif available is None or available < requested:
            run = getattr(self.electronic, "run", None)
            if not callable(run):
                raise TypeError("electronic driver must provide run() or a solved reference")
            run(nstates=nroots)

        if not point_driver:
            reference = self._electronic_frame(self.electronic)
            if not callable(getattr(self.electronic, "as_scanner", None)):
                raise TypeError("electronic driver must provide as_scanner()")
        reference_overlap_fn = self.electronic.overlap if point_driver else self._frame_overlap

        frames = np.empty(self.shape, dtype=object)
        roots = np.empty((*self.shape, self.nstates), dtype=int)
        raw_energies = np.empty((*self.shape, self.nstates), dtype=float)
        indices = tuple(np.ndindex(self.shape))

        def store(index, frame, point_energies, count):
            reference_overlap = abs(reference_overlap_fn(reference, frame))
            if reference_overlap.ndim != 2 or reference_overlap.shape[0] < requested:
                raise ValueError(
                    "reference overlap does not contain all requested states"
                )
            weights = reference_overlap[np.asarray(self.state_indices)]
            if point_driver:
                weights = weights[:, :nroots]
            rows, columns = linear_sum_assignment(-weights)
            if rows.size != self.nstates:
                raise RuntimeError("could not assign every requested electronic state")
            selected = columns[np.argsort(rows)]
            point_energies = np.asarray(point_energies, dtype=float)
            if point_energies.ndim != 1 or point_energies.size <= int(selected.max()):
                raise ValueError("electronic result has incompatible state energies")
            frames[index] = frame
            roots[index] = selected
            raw_energies[index] = point_energies[selected]
            if callable(progress):
                progress(count, self.ngrid, index)
            elif progress:
                print(f"electronic point {count}/{self.ngrid}", flush=True)

        if n_workers == 1:
            if worker_threads is not None and hasattr(self.electronic, "direct_ci_workers"):
                self.electronic.direct_ci_workers = int(worker_threads)
            scanner = _scanner_for(self.electronic, nroots)
            self._electronic_scanner = scanner
            template_mol = None if point_driver else getattr(self.electronic, "mol", None)
            for count, index in enumerate(indices, 1):
                result = scanner(
                    self._point_geometry(index, template_mol=template_mol)
                )
                store(
                    index,
                    self._electronic_frame(result),
                    getattr(result, "e_tot", getattr(result, "energies", None)),
                    count,
                )
        else:
            self._electronic_scanner = None
            tasks = []
            for index in overlap_tools.snake(self.shape):
                coordinates = np.asarray(
                    [self.x[axis][index[axis]] for axis in range(self.ndim)],
                    dtype=float,
                )
                tasks.append((index, self.coord.cartesian(coordinates)))
            worker_count = min(n_workers, self.ngrid)
            base, extra = divmod(len(tasks), worker_count)
            chunks = []
            start = 0
            for worker in range(worker_count):
                stop = start + base + (worker < extra)
                chunks.append(tuple(tasks[start:stop]))
                start = stop
            with ProcessPoolExecutor(
                max_workers=worker_count,
                initializer=_init_electronic_worker,
                initargs=(self.electronic, nroots, worker_threads),
            ) as executor:
                futures = [
                    executor.submit(_scan_electronic_worker, chunk)
                    for chunk in chunks
                ]
                count = 0
                for future in as_completed(futures):
                    for index, frame, point_energies in future.result():
                        count += 1
                        store(index, frame, point_energies, count)

        anchor = tuple(np.argmin(abs(axis)) for axis in self.x)
        self.mps_frames = self._overlap_frames = None
        if point_driver and hasattr(self.electronic, "overlap_frame"):
            self._overlap_frames = np.empty(self.shape, dtype=object)
            for index in indices:
                self._overlap_frames[index] = self.electronic.overlap_frame(frames[index], roots[index])
            if self.electronic.is_mps:
                self.mps_frames = self._overlap_frames
        self.frames = frames
        self.root_indices = roots
        self.raw_energies = raw_energies
        self.energy_offset = float(raw_energies[anchor][0])
        self.energies = raw_energies - self.energy_offset
        self.electronic_data = {
            "frames": frames,
            "root_indices": roots,
            "raw_energies": raw_energies,
            "energy_offset": self.energy_offset,
        }
        return self

    def scan(
        self,
        *,
        nroots=None,
        n_workers=None,
        worker_threads=1,
        progress=False,
    ):
        """Sample the configured electronic driver on this solver's DVR grid."""

        n_workers = resolve_workers(n_workers)
        if self.electronic is None:
            raise RuntimeError("No electronic driver is attached.")
        if self.coord.to_cartesian is not None:
            return self._scan_electronic(
                nroots=nroots,
                n_workers=n_workers,
                worker_threads=worker_threads,
                progress=progress,
            )
        if self.scan_provider is None or not hasattr(self.scan_provider, "_scan_ldr"):
            raise RuntimeError("No nuclear-grid electronic scanner is attached.")

        mode = self.overlap_mode
        scan_mode = "link-only" if mode in {"auto", "links"} else mode
        options = {}
        driver = self.electronic
        if self.state_indices is not None or self._ec_source is not None:
            required = self.nstates if self.state_indices is None else max(self.state_indices) + 1
            nroots = required if nroots is None else int(nroots)
            if nroots < required:
                raise ValueError("nroots must cover all retained states")
            options.update(scan_roots=nroots, nstates=self.nstates)
            if self.state_indices is not None:
                options["states"] = self.state_indices
            if self._ec_source is not None and self._needs_ec_fit(nroots):
                driver = self._ec_source
                options.update(ec=True, ec_tol=self.ec_tol)
                if self.training is not None:
                    options["training"] = self.training
        fitting = options.get("ec", False)
        energies, overlap_data, electronic_data = self.scan_provider._scan_ldr(
            driver,
            overlap_method=scan_mode,
            n_workers=n_workers,
            worker_threads=worker_threads,
            **options,
        )
        self.mps_frames = electronic_data.get("mps_frames")
        self._overlap_frames = electronic_data.get("overlap_frames")
        if fitting:
            self.electronic = electronic_data["ec"]
            self.ec_info = electronic_data["ec_info"]
        elif self.ec_info is not None:
            electronic_data["ec_info"] = self.ec_info

        energies = np.asarray(energies)
        expected = (*self.shape, self.nstates)
        if energies.shape != expected:
            raise ValueError(f"scanned energy shape {energies.shape} != {expected}")
        self.energies = energies
        self.electronic_data = electronic_data

        if mode == "none":
            self.set_overlaps()
        elif mode in {"auto", "links"}:
            links = getattr(self.scan_provider, "overlap_links", None)
            if links is None and isinstance(overlap_data, dict):
                links = overlap_data
            if links is None:
                raise RuntimeError("The electronic scan did not produce overlap links.")
            self.set_overlaps(links=links)
        else:
            overlaps = getattr(self.scan_provider, "overlap_matrix", None)
            if overlaps is None and overlap_data is not None:
                overlaps = overlap_data
            if overlaps is None:
                raise RuntimeError("The electronic scan did not produce full overlaps.")
            self.set_overlaps(overlaps=overlaps)
        return self

    def build_links(self):
        """Build nearest-neighbor electronic links from scanned local frames."""
        return self._build_overlaps("links")

    def _build_overlaps(self, mode):
        if mode == "none":
            return self.set_overlaps()
        if self._overlap_frames is None and (self.frames is None or self.root_indices is None):
            raise RuntimeError("scan electronic frames before building overlaps")

        overlap = self._frame_overlap
        if _uses_point_driver(self.electronic):
            overlap = self.electronic.overlap
            if mode != "full" and self._overlap_frames is None:
                overlap = getattr(self.electronic, "link", overlap)

        def selected_overlap(left, right):
            if self._overlap_frames is not None:
                return overlap(self._overlap_frames[left], self._overlap_frames[right],
                               method="exact" if mode == "full" else "link")
            value = overlap(self.frames[left], self.frames[right])
            return value[np.ix_(self.root_indices[left], self.root_indices[right])]

        if mode == "full":
            # Keep the grid indices so each endpoint uses its own tracked roots.
            indices = np.fromiter(np.ndindex(self.shape), dtype=object, count=self.ngrid)
            blocks = overlap_tools.full(indices, selected_overlap, nstates=self.nstates)
            return self.set_overlaps(overlaps=blocks)
        links = overlap_tools.nearest(
            self.shape,
            selected_overlap,
            periodic_axes=self.grid_periodic_axes,
        )
        return self.set_overlaps(links=links)

    def build(
        self,
        *,
        nroots=None,
        n_workers=None,
        worker_threads=1,
        progress=False,
    ):
        """Scan the electronic driver and build the requested overlap representation."""

        n_workers = resolve_workers(n_workers)
        self._bind_keo()
        self.scan(
            nroots=nroots,
            n_workers=n_workers,
            worker_threads=worker_threads,
            progress=progress,
        )
        if self.coord.to_cartesian is not None:
            self._build_overlaps(self.overlap_mode)
        return self

    @classmethod
    def from_domains(
        cls,
        domains,
        npts,
        nstates,
        *,
        mass=None,
        names=None,
        **kwargs,
    ):
        """Construct an LDR solver with a product sine DVR."""

        return cls(
            DVR(domains, npts, mass=mass, names=names),
            nstates,
            **kwargs,
        )

    def set_overlaps(self, *, overlaps=None, links=None):
        """Set one electronic-overlap representation."""

        if overlaps is not None and links is not None:
            raise ValueError("provide full overlaps or links, not both")
        if overlaps is not None:
            overlaps = np.asarray(overlaps, dtype=complex)
            expected = self.ngrid * self.nstates * self.ngrid * self.nstates
            if overlaps.size != expected:
                raise ValueError("overlaps have incompatible grid or state dimensions")
            overlaps = overlaps.reshape(
                self.ngrid,
                self.nstates,
                self.ngrid,
                self.nstates,
            )
        self.overlaps = overlaps
        self.links = links
        self.periodic_axes = tuple(
            axis
            for axis in self.grid_periodic_axes
            if links is not None
            and all(
                (axis, index) in links
                for index in np.ndindex(self.shape)
                if index[axis] == self.shape[axis] - 1
            )
        )
        self._kinetic_operators.clear()
        self._kinetic_operator_info.clear()
        self.kinetic_info = {"backend": "unbuilt"}
        return self

    def refine(self, *, method="linear"):
        """Insert one midpoint between each pair of source nodes on every axis.

        The new sine DVR contains all original nodes and uses walls one
        refined grid step outside the outermost nodes.
        """
        if not isinstance(self.dvr, DVR):
            raise ValueError("Midpoint refinement requires a product DVR.")
        bounds = [
            (x[0] - dx / 2, x[-1] + dx / 2)
            for x, dx in zip(self.x, self.dvr.dx)
        ]
        dvr = DVR(
            bounds,
            npts=tuple(2 * n - 1 for n in self.shape),
            mass=self.dvr.mass,
            names=self.dvr.names,
        )
        return self.interpolate(dvr, method=method)

    def interpolate(self, dvr=None, *, npts=None, method="linear"):
        """Return a linked LDR on a finer DVR in the same coordinates.

        Supply a target DVR or use `npts` to construct a sine DVR with the
        outermost source nodes as walls and the source masses and axis names.

        Synchronize the electronic gauge, interpolate the local Hamiltonian
        and midpoint link logarithms, then rotate back to local eigenstates.
        This adapts the single-spacing fit in the saved pyrazine example and
        the linked-product formulation of Xie and Gu (arXiv:2501.05003).
        Link interpolation is approximate and does not ensure a positive
        Gram matrix. Boundary link midpoints can require half-cell extrapolation.
        """
        from .interpolation import interpolate_linked

        if (dvr is None) == (npts is None):
            raise ValueError("Supply either a target DVR or npts.")
        if not isinstance(self.dvr, DVR) or self.grid_periodic_axes:
            raise ValueError("Interpolation requires nonperiodic product DVRs.")
        if npts is not None:
            bounds = [(axis[0], axis[-1]) for axis in self.x]
            dvr = DVR(bounds, npts, mass=self.dvr.mass, names=self.dvr.names)
        if not isinstance(dvr, DVR) or dvr.ndim != self.ndim or dvr.periodic_axes:
            raise ValueError("Target must be a nonperiodic DVR with the same number of axes.")
        if self.links is None or self.energies is None or callable(self.energies):
            raise ValueError("Supply static local energies and nearest-neighbor links.")
        if self.axis_kinetics is None or dvr.mass != self.dvr.mass:
            raise ValueError("Use product DVR kinetics with the same masses on both grids.")
        if method not in ("linear", "cubic"):
            raise ValueError("method must be 'linear' or 'cubic'.")
        energies, links = interpolate_linked(
            self.dvr, dvr, self._energies(), self.links, method=method
        )
        return LDR(
            dvr,
            self.nstates,
            energies=energies,
            links=links,
            average_paths=self.average_paths,
            kinetic_backend=self.kinetic_backend,
        )

    def set_diabatic(self, potential, *, representation="full", unitarize=False):
        """Diagonalize a diabatic potential field and construct local overlaps."""

        potential = np.asarray(potential, dtype=complex)
        expected = (*self.shape, self.nstates, self.nstates)
        if potential.shape != expected:
            raise ValueError(f"potential shape {potential.shape} != {expected}")
        energies, frames = np.linalg.eigh(potential)
        self.energies = energies
        self.frames = frames

        if representation == "full":
            self.set_overlaps(overlaps=overlap_tools.from_frames(frames))
        elif representation == "links":
            self.set_overlaps(
                links=overlap_tools.nearest(
                    self.shape,
                    lambda left, right: (
                        frames[left].conj().T @ frames[right]
                    ),
                    unitarize=unitarize,
                    periodic_axes=self.grid_periodic_axes,
                )
            )
        else:
            raise ValueError("representation must be 'full' or 'links'")
        return self

    def _energies(self, time=0.0):
        values = self.energies(time) if callable(self.energies) else self.energies
        if values is None:
            return np.zeros((*self.shape, self.nstates), dtype=float)
        values = np.asarray(values)
        expected = (*self.shape, self.nstates)
        if values.shape != expected:
            raise ValueError(f"energies shape {values.shape} != {expected}")
        return values

    def _kinetic_matrix_data(self):
        if self.kinetic is None:
            if self.axis_kinetics is not None:
                return self.dvr.kinetic()
            if self.keo is None and self._keo_spec is not None:
                raise RuntimeError("call LDR.build() to construct the configured KEO")
            to_sparse = getattr(self.keo, "to_sparse", None)
            if callable(to_sparse):
                return to_sparse()
            to_dense = getattr(self.keo, "to_dense", None)
            if callable(to_dense):
                return to_dense()
            raise TypeError("this structured KEO has no direct LDR representation")
        descriptor = _toeplitz_descriptor(self.kinetic)
        if descriptor is not None:
            return scipy.linalg.toeplitz(*descriptor)
        descriptor = _sine_descriptor(self.kinetic)
        if descriptor is not None:
            column, row, hankel = descriptor
            indices = np.arange(column.size)
            return scipy.linalg.toeplitz(column, row) + hankel[
                indices[:, None] + indices[None, :]
            ]
        return self.kinetic

    def kinetic_matrix(self, *, sparse=False):
        """Return the overlap-dressed nuclear kinetic operator."""

        nuclear = self._kinetic_matrix_data()

        if sparse:
            if self.overlaps is not None:
                blocks = self.overlaps.reshape(
                    self.ngrid,
                    self.nstates,
                    self.ngrid,
                    self.nstates,
                )
                return kinetic_tools.dress(
                    nuclear,
                    lambda i, j: blocks[i, :, j, :],
                    nstates=self.nstates,
                    symmetrize=True,
                )
            if self.links is not None:
                return kinetic_tools.linked(
                    nuclear,
                    self.shape,
                    self.links,
                    nstates=self.nstates,
                    average_paths=self.average_paths,
                    periodic_axes=self.periodic_axes,
                )
            return sp.kron(
                sp.csr_matrix(nuclear),
                sp.eye(self.nstates, format="csr"),
                format="csr",
            )

        return kinetic_tools.matrix(
            nuclear,
            self.shape,
            self.nstates,
            overlaps=self.overlaps,
            links=self.links,
            average_paths=self.average_paths,
            periodic_axes=self.periodic_axes,
        )

    def kinetic_operator(self, *, backend=None):
        """Return the matrix-free overlap-dressed nuclear kinetic operator."""

        backend = self.kinetic_backend if backend is None else backend
        backend = str(backend).lower().replace("_", "-")
        if backend not in {"auto", "generic", "prefix-fft"}:
            raise ValueError("backend must be 'auto', 'generic', or 'prefix-fft'")
        if backend in self._kinetic_operators:
            self.kinetic_info = dict(self._kinetic_operator_info[backend])
            return self._kinetic_operators[backend]
        if isinstance(self.keo, keo_tools.SOP) and backend == "auto" and not self.periodic_axes:
            operator = kinetic_tools.factorized_operator(
                self.keo, self.shape, self.nstates, links=self.links,
                overlaps=self.overlaps, average_paths=self.average_paths)
            self.kinetic_info = dict(operator.info)
            self._kinetic_operators[backend] = operator
            self._kinetic_operator_info[backend] = dict(self.kinetic_info)
            return operator
        if isinstance(self.keo, keo_tools.MPOComponents) and backend == "auto":
            raise NotImplementedError(
                "matrix-free curvilinear KEO propagation uses TNLDR.from_ldr(); "
                "request kinetic_backend='generic' to materialize it explicitly"
            )

        linked = (
            self.links is not None
            and self.overlaps is None
            and not self.average_paths
            and not self.periodic_axes
        )
        eligible_1d = (
            linked
            and self.ndim == 1
            and (self.axis_kinetics is not None or self.kinetic is not None)
        )
        eligible_nd = linked and self.ndim > 1 and self.axis_kinetics is not None
        if backend == "prefix-fft" and not (eligible_1d or eligible_nd):
            raise ValueError(
                "prefix-fft requires a product-grid KEO, nearest-neighbor links, "
                "and linked-product transport"
            )
        if (eligible_1d or eligible_nd) and backend in {"auto", "prefix-fft"}:
            try:
                if eligible_1d:
                    prefix_kinetic = (
                        self.axis_kinetics[0]
                        if self.axis_kinetics is not None
                        else self.kinetic
                    )
                    if sp.issparse(prefix_kinetic):
                        prefix_kinetic = prefix_kinetic.toarray()
                    operator = kinetic_tools.PrefixFFT(prefix_kinetic, self.links)
                else:
                    operator = kinetic_tools.PrefixFFTND(
                        self.axis_kinetics,
                        self.shape,
                        self.links,
                    )
            except (KeyError, ValueError, np.linalg.LinAlgError):
                if backend == "prefix-fft":
                    raise
            else:
                self.kinetic_info = dict(operator.info)
                linear_operator = operator.aslinearoperator()
                self._kinetic_operators[backend] = linear_operator
                self._kinetic_operator_info[backend] = dict(self.kinetic_info)
                return linear_operator

        operator = kinetic_tools.operator(
            self._kinetic_matrix_data(),
            self.shape,
            self.nstates,
            overlaps=self.overlaps,
            links=self.links,
            average_paths=self.average_paths,
            periodic_axes=self.periodic_axes,
        )
        self.kinetic_info = {"backend": "generic"}
        self._kinetic_operators[backend] = operator
        self._kinetic_operator_info[backend] = dict(self.kinetic_info)
        return operator

    def hamiltonian(self, time=0.0, *, sparse=False, matrix_free=False):
        """Return the LDR Hamiltonian at ``time``."""

        diagonal = self._energies(time).reshape(-1)
        if matrix_free:
            kinetic = self.kinetic_operator()

            def matvec(vector):
                vector = np.asarray(vector).reshape(-1)
                return kinetic @ vector + diagonal * vector

            return sla.LinearOperator(
                (self.size, self.size),
                matvec=matvec,
                rmatvec=matvec,
                dtype=np.result_type(kinetic.dtype, diagonal.dtype, complex),
            )
        if sparse:
            return self.kinetic_matrix(sparse=True) + sp.diags(
                diagonal,
                format="csr",
            )
        return self.kinetic_matrix() + np.diag(diagonal)

    def eigenstates(self, roots=None, *, time=0.0, matrix_free=False):
        """Return ascending eigenvalues and column eigenvectors of the Hermitian LDR Hamiltonian.

        By default return the full spectrum. With `roots`, return the lowest
        requested states. Matrix-free iteration requires fewer than
        `self.size - 1` roots. Each vector can be reshaped to
        `(*self.shape, self.nstates)`.
        """
        if roots is not None and (
            isinstance(roots, (bool, np.bool_))
            or not isinstance(roots, (int, np.integer))
            or not 1 <= roots <= self.size
        ):
            raise ValueError(f"roots must be an integer from 1 to {self.size}.")
        if matrix_free:
            if roots is None or roots >= self.size - 1:
                raise ValueError("matrix-free diagonalization requires roots < size - 1.")
            energies, vectors = sla.eigsh(
                self.hamiltonian(time, matrix_free=True), k=roots, which="SA"
            )
            order = np.argsort(energies)
            return energies[order], vectors[:, order]

        subset = None if roots is None or roots == self.size else (0, roots - 1)
        return scipy.linalg.eigh(self.hamiltonian(time), subset_by_index=subset)

    def _trace(self, time=0.0):
        if self.kinetic is None and self.axis_kinetics is not None:
            kinetic_trace = sum(
                _kinetic_trace(axis_kinetic) * (self.ngrid // axis_size)
                for axis_kinetic, axis_size in zip(
                    self.axis_kinetics,
                    self.shape,
                )
            )
        elif self.kinetic is not None:
            kinetic_trace = _kinetic_trace(self.kinetic)
        elif isinstance(self.keo, keo_tools.SOP):
            kinetic_trace = self.keo.trace()
        else:
            kinetic_trace = _kinetic_trace(self._kinetic_matrix_data())
        return self.nstates * kinetic_trace + np.sum(self._energies(time))

    @staticmethod
    def _validate_steps(dt, nsteps, nout=1):
        dt = float(dt)
        nsteps = int(nsteps)
        nout = int(nout)
        if dt <= 0.0 or nsteps < 0 or nout <= 0:
            raise ValueError("dt and nout must be positive and nsteps non-negative")
        return dt, nsteps, nout

    def _state_vector(self, state):
        state = np.asarray(state, dtype=complex)
        expected = (*self.shape, self.nstates)
        if state.shape == expected:
            return state.reshape(-1)
        if state.shape == (self.size,):
            return state.copy()
        raise ValueError(f"state shape {state.shape} != {expected} or {(self.size,)}")

    def _surface_labels(self, state, energy_order):
        if (isinstance(state, (bool, np.bool_)) or not isinstance(state, (int, np.integer))
                or not 0 <= state < self.nstates):
            raise ValueError(f"state must lie in [0, {self.nstates})")
        if energy_order and self.energies is not None:
            return np.argsort(self._energies(), axis=-1)[..., state]
        return np.full(self.shape, state, dtype=int)

    def transition_dipole(self, state=1, *, source=0, energy_order=True):
        """Return the EC transition vector in the local electronic frame at each node."""
        if self._overlap_frames is None or not callable(getattr(self.electronic, "transition_dipole", None)):
            raise ValueError("Automatic dipole evaluation requires a molecular EC scan. Otherwise provide dipole")
        bra = self._surface_labels(state, energy_order)
        ket = self._surface_labels(source, energy_order)
        values = np.empty((*self.shape, 3), complex)
        for idx in np.ndindex(self.shape):
            values[idx] = self.electronic.transition_dipole(
                self._overlap_frames[idx], bra[idx], ket[idx])
        return values

    def vertical(self, state=1, *, source=0, condon=True, dipole=None, polarization=None,
                 harmonic=False, envelope=None, energy_order=True, anchor=None):
        """Prepare a normalized vertical excitation from a single surface.

        Default to its DVR ground state and a constant transition amplitude.
        harmonic=True uses a local quadratic approximation to the sampled PES.
        With condon=False use EC transition dipoles, or supply local
        <target|mu|source> values (scalar or Cartesian per grid point).
        For vectors, polarization defaults to the strongest linear direction
        for this envelope. The result is stored in self.polarization.
        This is a fixed-orientation preparation without pulse dynamics.
        """
        from .preparation import project_dipole

        if not isinstance(condon, (bool, np.bool_)):
            raise TypeError("condon must be boolean")
        if condon and (dipole is not None or polarization is not None):
            raise ValueError("Use condon=False with a transition dipole or polarization")
        if harmonic and envelope is not None:
            raise ValueError("Choose harmonic preparation or supply an envelope")
        target = self._surface_labels(state, energy_order)
        if not condon:
            if dipole is None:
                dipole = self.transition_dipole(state, source=source, energy_order=energy_order)
            dipole = np.asarray(dipole, dtype=complex)
            if dipole.shape not in (self.shape, (*self.shape, 3)) or not np.isfinite(dipole).all():
                raise ValueError("Supply one finite scalar or Cartesian dipole per grid point")
            if dipole.shape == self.shape and polarization is not None:
                raise ValueError("A scalar dipole is already projected")
        if envelope is None:
            envelope = self.ground_state(state=source, energy_order=energy_order, harmonic=harmonic)
        # A local dipole carries the target phase and cancels the source phase.
        labels = target if condon else self._surface_labels(source, energy_order)
        amplitudes = self._aligned_envelope(envelope, labels, anchor)
        self.polarization = None
        if not condon:
            if dipole.shape != self.shape:
                dipole, self.polarization = project_dipole(dipole, amplitudes, polarization)
            amplitudes *= dipole
        return self._packet(amplitudes, target, normalize=True)

    def gaussian(self, center=None, widths=None, state=0, *, momenta=0., source=0,
                 energy_order=True, anchor=None):
        """Prepare a harmonic Gaussian or specify independent probability widths.

        Omit center and widths together to derive a correlated Gaussian from
        the source surface. Supplied values follow DVR axis order. Scalar
        widths and momenta broadcast. No periodic images are added.
        """
        if center is None and widths is None:
            envelope = self.ground_state(state=source, energy_order=energy_order, harmonic=True)
            momenta = np.broadcast_to(np.asarray(momenta, float), (self.ndim,))
            if not np.isfinite(momenta).all():
                raise ValueError("momenta must be finite")
            if np.any(momenta):
                envelope *= np.exp(1j * (self.points @ momenta)).reshape(self.shape)
            return self.wavepacket(envelope, state, energy_order=energy_order, anchor=anchor)
        if center is None or widths is None:
            raise ValueError("Provide both center and widths or omit both")
        from pyqed import gwp

        center = np.atleast_1d(np.asarray(center, dtype=float))
        widths = np.broadcast_to(np.asarray(widths, dtype=float), (self.ndim,))
        momenta = np.broadcast_to(np.asarray(momenta, dtype=float), (self.ndim,))
        if center.shape != (self.ndim,) or not np.isfinite(center).all():
            raise ValueError("center must have one finite value per axis")
        if not np.isfinite(widths).all() or np.any(widths <= 0):
            raise ValueError("widths must be finite and positive")
        if not np.isfinite(momenta).all():
            raise ValueError("momenta must be finite")
        envelope = 1.
        for i, axis in enumerate(self.dvr.axes):
            values = gwp(axis.x, a=0.5 / widths[i]**2, x0=center[i], p0=momenta[i])
            weights = getattr(axis, "w", self.dvr.dx[i])
            envelope = np.multiply.outer(envelope, values * np.sqrt(weights))
        return self.wavepacket(envelope, state, energy_order=energy_order, anchor=anchor)

    def wavepacket(
        self,
        envelope,
        state=0,
        *,
        anchor=None,
        normalize=True,
        support_threshold=None,
        energy_order=True,
    ):
        """Build a gauge-consistent packet in one energy-ordered adiabatic state."""

        labels = self._surface_labels(state, energy_order)
        amplitudes = self._aligned_envelope(envelope, labels, anchor, support_threshold)
        return self._packet(amplitudes, labels, normalize)

    def _aligned_envelope(self, envelope, labels, anchor, support_threshold=None):
        envelope = np.asarray(envelope, dtype=complex)
        if envelope.shape != self.shape:
            raise ValueError(f"envelope shape {envelope.shape} != {self.shape}")
        if anchor is None:
            anchor = tuple(np.unravel_index(np.argmax(np.abs(envelope)), self.shape))
        else:
            anchor = tuple(int(i) for i in anchor)

        support = None
        if support_threshold is not None:
            support_threshold = float(support_threshold)
            if support_threshold < 0.0:
                raise ValueError("support_threshold must be nonnegative")
            scale = float(np.max(np.abs(envelope)))
            if scale == 0.0:
                raise ValueError("wavepacket envelope has zero norm")
            support = np.abs(envelope) > support_threshold * scale
            envelope = np.where(support, envelope, 0.0)

        if self.links is not None:
            gauge = overlap_tools.phase_gauge(
                self.shape,
                self.links,
                state=labels,
                anchor=anchor,
                support=support,
            )
        elif self.overlaps is not None:
            blocks = self.overlaps.reshape(
                self.ngrid,
                self.nstates,
                self.ngrid,
                self.nstates,
            )
            links = {}
            for left in np.ndindex(self.shape):
                left_flat = np.ravel_multi_index(left, self.shape)
                for axis, size in enumerate(self.shape):
                    if left[axis] + 1 >= size:
                        continue
                    right = list(left)
                    right[axis] += 1
                    right = tuple(right)
                    right_flat = np.ravel_multi_index(right, self.shape)
                    links[(axis, left)] = blocks[
                        left_flat, :, right_flat, :
                    ]
            gauge = overlap_tools.phase_gauge(
                self.shape,
                links,
                state=labels,
                anchor=anchor,
                support=support,
            )
        else:
            gauge = np.ones(self.shape, dtype=complex)

        return envelope * gauge

    def _packet(self, amplitudes, labels, normalize):
        packet = np.zeros((*self.shape, self.nstates), dtype=complex)
        np.put_along_axis(packet, labels[..., None], amplitudes[..., None], axis=-1)
        if normalize:
            norm = np.linalg.norm(packet)
            if not np.isfinite(norm) or norm == 0.0:
                raise ValueError("wavepacket must have finite nonzero norm")
            packet /= norm
        return packet

    def run(
        self,
        state,
        dt,
        nsteps,
        *,
        nout=1,
        t0=0.0,
        matrix_free=True,
        method="expm_multiply",
        absorber=None,
    ):
        r"""Propagate a wavepacket, optionally with $H\to H-iW$."""

        dt, nsteps, nout = self._validate_steps(dt, nsteps, nout)
        vector = self._state_vector(state)
        initial_norm = float(np.vdot(vector, vector).real)
        absorber_diagonal = None
        if absorber is not None:
            absorber = np.asarray(absorber, dtype=float)
            if absorber.shape == self.shape:
                absorber = np.repeat(absorber.reshape(-1), self.nstates)
            elif absorber.shape == (*self.shape, self.nstates):
                absorber = absorber.reshape(-1)
            elif absorber.shape != (self.size,):
                raise ValueError(
                    "absorber must match the nuclear grid or vibronic state"
                )
            if not np.all(np.isfinite(absorber)):
                raise ValueError("absorber values must be finite")
            if np.any(absorber < 0.0):
                raise ValueError("absorber values must be nonnegative")
            absorber_diagonal = absorber

        def effective_hamiltonian(time):
            operator = self.hamiltonian(
                time, matrix_free=matrix_free, sparse=not matrix_free
            )
            if absorber_diagonal is None:
                return operator
            if matrix_free:
                def matvec(value):
                    shape = np.asarray(value).shape
                    value = np.asarray(value).reshape(-1)
                    result = operator @ value - 1j * absorber_diagonal * value
                    return np.asarray(result).reshape(shape)

                def rmatvec(value):
                    shape = np.asarray(value).shape
                    value = np.asarray(value).reshape(-1)
                    result = (
                        operator.rmatvec(value)
                        + 1j * absorber_diagonal * value
                    )
                    return np.asarray(result).reshape(shape)

                return sla.LinearOperator(
                    operator.shape,
                    matvec=matvec,
                    rmatvec=rmatvec,
                    dtype=np.result_type(operator.dtype, complex),
                )
            return operator - 1j * sp.diags(absorber_diagonal, format="csr")

        def effective_trace(time=0.0):
            trace = self._trace(time)
            if absorber_diagonal is not None:
                trace -= 1j * np.sum(absorber_diagonal)
            return trace

        states = [vector.reshape(*self.shape, self.nstates).copy()]
        times = [float(t0)]

        static_interval = (
            method == "expm_multiply"
            and not callable(self.energies)
            and nsteps > 0
            and nsteps % nout == 0
        )
        if static_interval:
            hamiltonian = effective_hamiltonian(float(t0))
            flat_states = sla.expm_multiply(
                -1j * hamiltonian,
                vector,
                start=0.0,
                stop=nsteps * dt,
                num=nsteps // nout + 1,
                endpoint=True,
                traceA=-1j * effective_trace(float(t0)),
            )
            states = [
                value.reshape(*self.shape, self.nstates).copy()
                for value in flat_states
            ]
            times = list(float(t0) + np.arange(len(states)) * nout * dt)
            vector = flat_states[-1]
        else:
            for step in range(1, nsteps + 1):
                midpoint = float(t0) + (step - 0.5) * dt
                if method == "expm_multiply":
                    hamiltonian = effective_hamiltonian(midpoint)
                    vector = sla.expm_multiply(
                        -1j * dt * hamiltonian,
                        vector,
                        traceA=-1j * dt * effective_trace(midpoint),
                    )
                elif method == "expm":
                    hamiltonian = self.hamiltonian(midpoint)
                    if absorber_diagonal is not None:
                        hamiltonian -= 1j * np.diag(absorber_diagonal)
                    vector = scipy.linalg.expm(-1j * dt * hamiltonian) @ vector
                else:
                    raise ValueError("method must be 'expm_multiply' or 'expm'")

                if step % nout == 0 or step == nsteps:
                    states.append(vector.reshape(*self.shape, self.nstates).copy())
                    times.append(float(t0) + step * dt)

        self.state = states[-1]
        self.states = np.asarray(states)
        self.times = np.asarray(times)
        self.norm = np.asarray(
            [np.vdot(value, value).real for value in self.states.reshape(len(states), -1)]
        )
        self.absorbed_probability = initial_norm - self.norm
        self.energy = self.expectation(self.state, time=self.times[-1]).real
        self.success = True
        self.message = "real-time propagation completed"
        return self

    def ground_state(
        self,
        initial=None,
        *,
        state=None,
        harmonic=False,
        energy_order=True,
        dt=0.1,
        nsteps=1000,
        tol=1.0e-10,
        matrix_free=True,
    ):
        """Prepare a nuclear envelope or solve the full coupled ground state.

        With an electronic state index, return normalized DVR coefficients
        on that single Born-Oppenheimer surface at time zero. Use the bare
        nuclear KEO without electronic overlaps, derivative couplings or
        diagonal adiabatic corrections. Set energy_order=False to select
        a retained channel by position instead of local energy rank.

        harmonic=True adapts the Wilson GF method (Wilson, Decius and
        Cross, Molecular Vibrations, 1955). Freeze the inverse mass metric
        at a grid-fitted quadratic minimum and retain mixed curvatures.
        This local Gaussian approximation omits anharmonicity.

        Without a state index, propagate the coupled initial ket in imaginary
        time using dt and nsteps. Return self with the result in self.state.
        """
        if harmonic and state is None:
            raise ValueError("Harmonic preparation requires a source state")
        if state is not None:
            if initial is not None:
                raise ValueError("initial is for coupled imaginary-time propagation only")
            if self.energies is None:
                raise RuntimeError("Supply electronic energies or call build() first")
            labels = self._surface_labels(state, energy_order)
            potential = np.take_along_axis(self._energies(), labels[..., None], axis=-1)
            if harmonic:
                from .preparation import harmonic_envelope
                envelope = harmonic_envelope(self, potential[..., 0])
                norm = np.linalg.norm(envelope)
                if not np.isfinite(norm) or norm == 0:
                    raise ValueError("Harmonic envelope is unresolved. Refine the grid")
                return envelope / norm
            factorized = matrix_free and self.ngrid > 2 and isinstance(self.keo, keo_tools.SOP)
            kinetic = self.keo.to_linear_operator() if factorized else self._kinetic_matrix_data()
            diagonal = sp.diags(potential.ravel(), format="csr")
            if matrix_free and self.ngrid > 2:
                operator = sla.aslinearoperator(kinetic) + sla.aslinearoperator(diagonal)
                start = np.random.default_rng(0).normal(size=self.ngrid)
                _, vectors = sla.eigsh(operator, k=1, which="SA", tol=tol, v0=start)
            else:
                matrix = kinetic.toarray() if sp.issparse(kinetic) else np.asarray(kinetic)
                _, vectors = scipy.linalg.eigh(matrix + diagonal.toarray(), subset_by_index=(0, 0))
            return vectors[:, 0].reshape(self.shape)

        dt, nsteps, _ = self._validate_steps(dt, nsteps)
        if nsteps == 0:
            raise ValueError("ground_state requires at least one step")
        if tol <= 0.0:
            raise ValueError("tol must be positive")
        if initial is None:
            rng = np.random.default_rng(0)
            vector = rng.normal(size=self.size).astype(complex)
        else:
            vector = self._state_vector(initial)
        norm = np.linalg.norm(vector)
        if norm == 0.0:
            raise ValueError("initial state has zero norm")
        vector /= norm

        hamiltonian = self.hamiltonian(
            sparse=not matrix_free,
            matrix_free=matrix_free,
        )
        trace = self._trace()
        history = []
        previous = None
        converged = False
        for step in range(1, nsteps + 1):
            vector = sla.expm_multiply(
                -dt * hamiltonian,
                vector,
                traceA=-dt * trace,
            )
            vector /= np.linalg.norm(vector)
            energy = np.vdot(vector, hamiltonian @ vector).real
            history.append((step * dt, energy))
            if previous is not None and abs(energy - previous) < tol:
                converged = True
                break
            previous = energy

        self.state = vector.reshape(*self.shape, self.nstates)
        self.states = self.state[None, ...]
        self.times = np.asarray([step * dt])
        self.norm = np.asarray([1.0])
        self.energy = float(energy)
        self.history = np.asarray(history)
        self.success = converged
        self.message = (
            "imaginary-time propagation converged"
            if converged
            else "imaginary-time propagation reached nsteps"
        )
        return self

    def thermal(self, beta, *, normalize=True):
        r"""Return the canonical density matrix $e^{-\beta H}$ in the LDR basis."""

        beta = float(beta)
        if beta < 0.0:
            raise ValueError("beta must be non-negative")
        density = scipy.linalg.expm(-beta * self.hamiltonian())
        if normalize:
            density /= np.trace(density)
        self.density = density.reshape(
            *self.shape,
            self.nstates,
            *self.shape,
            self.nstates,
        )
        return self.density

    def QME(self, density, dt, nsteps, *, nout=1, t0=0.0):
        """Propagate a density matrix with the Liouville-von Neumann equation."""

        dt, nsteps, nout = self._validate_steps(dt, nsteps, nout)
        density = np.asarray(density, dtype=complex).reshape(self.size, self.size)
        densities = [density.copy()]
        times = [float(t0)]
        for step in range(1, nsteps + 1):
            midpoint = float(t0) + (step - 0.5) * dt
            propagator = scipy.linalg.expm(-1j * dt * self.hamiltonian(midpoint))
            density = propagator @ density @ propagator.conj().T
            if step % nout == 0 or step == nsteps:
                densities.append(density.copy())
                times.append(float(t0) + step * dt)
        self.density = np.asarray(densities).reshape(
            len(densities),
            *self.shape,
            self.nstates,
            *self.shape,
            self.nstates,
        )
        self.times = np.asarray(times)
        self.success = True
        self.message = "density-matrix propagation completed"
        return self

    def expectation(self, state, *, time=0.0):
        r"""Return $\langle\Psi|H|\Psi\rangle/\langle\Psi|\Psi\rangle$."""

        vector = self._state_vector(state)
        norm = np.vdot(vector, vector)
        if norm == 0.0:
            raise ValueError("state has zero norm")
        return np.vdot(vector, self.hamiltonian(time, matrix_free=True) @ vector) / norm

    def electronic_density(self, state=None):
        """Return the reduced electronic density matrix."""

        state = self.state if state is None else state
        psi = self._state_vector(state).reshape(self.ngrid, self.nstates)
        return psi.conj().T @ psi

    def nuclear_density(self, state=None):
        """Return the nuclear probability on the product grid."""

        state = self.state if state is None else state
        psi = self._state_vector(state).reshape(self.ngrid, self.nstates)
        return np.sum(np.abs(psi) ** 2, axis=1).reshape(self.shape)
