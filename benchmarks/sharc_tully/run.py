"""Run a model-specific SHARC executable on the PyQED ensemble."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import re
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from pyqed import num_workers
from benchmarks.tully_dual_scattering import MASS, MOMENTA, duration, initial, plot

AU_TO_FS = 0.024188843265857
EDC_CONSTANT = 0.1
AMU_TO_AU = 1822.8884862086923


def run_one(job, executable, *, check_algorithm=False, read_trace=None):
    p, i, scheme = job
    x, k, seed = initial(p, i)
    steps = 1 if check_algorithm else duration(p)
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder/'QM').mkdir()
        (folder/'geom').write_text(f'H 1 {x:.16g} 0 0 {MASS/AMU_TO_AU:.16g}\n')
        (folder/'veloc').write_text(f'{k/MASS:.16g} 0 0\n')
        (folder/'input').write_text(f"""geomfile "geom"
veloc external
velocfile "veloc"
nstates 2
charge 0
state 1 mch
coeff auto
rngseed {seed}
ezero 0
stepsize {AU_TO_FS}
tmax {(steps + 1.e-6)*AU_TO_FS}
nsubsteps 1
surf diagonal
coupling nacdr
grad_all
nac_all
ekincorrect parallel_nac
reflect_frustrated none
hopping_procedure standard
decoherence_scheme {'edc_legacy' if scheme=='edc' else 'none'}
decoherence_param {EDC_CONSTANT}
printlevel {3 if check_algorithm else 0}
nowrite_restart_files
output_format ascii
output_dat_steps {1 if read_trace else steps}
""")
        result = subprocess.run([executable, 'input'], cwd=tmp, capture_output=True, text=True)
        xyz = folder/'output.xyz'
        frames = xyz.read_text().splitlines() if xyz.exists() else []
        if result.returncode or len(frames)<3 or abs(float(frames[-2].split()[1])-steps*AU_TO_FS)>0.00001:
            log = folder/'output.log'
            raise RuntimeError(result.stderr[-2000:] + (log.read_text()[-2000:] if log.exists() else ''))
        if check_algorithm:
            trace = (folder/'output.log').read_text()
            if 'Doing fewest switches SH' not in trace or 'Doing army ants' in trace:
                raise RuntimeError('SHARC benchmark requires ordinary unweighted FSSH.')
            if scheme == 'edc' and 'Decoherence (Granucci & Persico)' not in trace:
                raise RuntimeError('SHARC did not execute the amplitude-decay EDC step.')
            if scheme == 'edc':
                setting = re.search(r'Decoherence constant is\s+([0-9.]+) Hartree', trace)
                if not setting or float(setting[1]) != EDC_CONSTANT:
                    raise RuntimeError(f'SHARC did not load the requested EDC constant {EDC_CONSTANT} Ha.')
        state = int(frames[-2].split()[-1])-1
        pos = float(frames[-1].split()[1])
        if state not in (0, 1) or not np.isfinite(pos):
            raise ValueError(frames[-3:])
        if read_trace:
            return read_trace(folder/'output.dat')
        return p, i, scheme, 2*int(pos>=0)+state, pos


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('executable', type=Path)
    parser.add_argument('--ntraj', type=int, default=64)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.ntraj < 1:
        parser.error('ntraj must be positive')
    jobs = [(p, i, s) for p in MOMENTA for i in range(args.ntraj) for s in ('none', 'edc')]
    for scheme in ('none', 'edc'):
        run_one((MOMENTA[0], 0, scheme), args.executable.resolve(), check_algorithm=True)
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=num_workers()) as pool:
        rows = list(pool.map(partial(run_one, executable=args.executable.resolve()), jobs))
    counts = {str(p): {s: np.bincount([r[3] for r in rows if r[0]==p and r[2]==s],
                                      minlength=4).tolist() for s in ('none','edc')} for p in MOMENTA}
    args.output.mkdir(exist_ok=True, parents=True)
    data = dict(sampling='ordinary FSSH', edc_scheme='edc_legacy', edc_constant=EDC_CONSTANT, ntraj=args.ntraj, workers=num_workers(), counts=counts, rows=rows,
                trajectory_wall_seconds=perf_counter()-started)
    (args.output/'sharc.json').write_text(json.dumps(data, indent=2))
    summary = args.output/'summary.json'
    if summary.exists():
        plot(json.loads(summary.read_text()), args.output, sharc=data)


if __name__ == '__main__':
    main()
