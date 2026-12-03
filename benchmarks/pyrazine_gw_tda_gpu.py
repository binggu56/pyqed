"""Prepare, time and plot float64 Pyrazine GW/TDA screening and MO contractions.

Run 'prepare fixture.npz' in PyQED, 'time fixture.npz report.json' on a CUDA
node, then 'plot report.json' locally. Use one BLAS thread per trajectory.
The fixed spectral basis comes from the production CPU eigensolve. Timings
cover all 30 directional contractions and the full outputs for CPU consumers.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
from time import perf_counter

import numpy as np


from pyqed.gw.surface_contractions import contractions


def prepare(path):
    from unittest.mock import patch
    from pyqed import num_workers
    from pyqed.gw import response, response_storage, subspace_response as sub
    from examples.namd.gw_tda_fssh import reference
    num_workers(1)
    ref = reference('pyrazine')
    a = dict(nocc=ref.nocc)
    derivatives = {k: [] for k in ('df', 'dc', 'dg')}
    expected = {}
    def save(key, value):
        expected.setdefault(key, []).append(value.copy())
    transform, screening = response._surface_mo_factors, sub.screening
    gap_matrix, cached = sub.gap_matrix, response_storage.reference_value

    def mo(f, c):
        a.update(f=f.v, c=c.v)
        derivatives['df'].append(f.d.copy())
        derivatives['dc'].append(c.d.copy())
        value = transform(f, c)
        save('mo', value.v)
        save('dmo', value.d)
        return value

    def gap(*args):
        g = gap_matrix(*args)
        a['gap'] = np.diag(g.v)
        np.testing.assert_array_equal(g.v, np.diag(a['gap']))
        derivatives['dg'].append(g.d.copy())
        return g

    def cached_value(key, fn):
        value = cached(key, fn)
        if key == 'screened_pairs':
            a['poles'], a['basis'] = value[:2]
        return value

    def screen(*args, surface_coulomb):
        with patch.object(sub, 'gap_matrix', gap), patch.object(response_storage, 'reference_value', cached_value):
            w, m = screening(*args, surface_coulomb=surface_coulomb)
        for key, x in [('dpoles',w.d), ('coupling',m.v), ('dcoupling',m.d),
                       ('coul',surface_coulomb.v), ('dcoul',surface_coulomb.d)]:
            save(key,x)
        return w,m

    with patch.object(response, '_surface_mo_factors', mo), patch.object(sub, 'screening', screen):
        ref._surface_response(max_memory=400)
    a.update({k: np.concatenate(v) for k,v in derivatives.items()})
    errors = {}
    for k, x in contractions(np, a).items():
        y = np.concatenate(expected[k]) if k.startswith('d') else expected[k][0]
        np.testing.assert_allclose(x, y, rtol=1e-10, atol=1e-10)
        errors[k] = float(np.max(np.abs(x-y)))
    np.savez_compressed(path, **a)
    path.with_suffix('.validation.json').write_text(json.dumps(errors, indent=2))


def time_fixture(path, output):
    import cupy as cp
    from threadpoolctl import threadpool_info, threadpool_limits
    with np.load(path) as archive:
        host = {k: np.ascontiguousarray(archive[k]) for k in archive.files if k != 'nocc'}
        host['nocc'] = int(archive['nocc'])
    sync = cp.cuda.Device().synchronize
    times = []
    with threadpool_limits(1):
        libraries = threadpool_info()
        for trial in range(8):
            row = {}
            for backend in (('cpu','gpu') if trial%2 == 0 else ('gpu','cpu')):
                if backend == 'cpu':
                    t = perf_counter()
                    cpu = contractions(np, host)
                    row['cpu'] = perf_counter()-t
                else:
                    sync()
                    t = perf_counter()
                    device = {k: cp.asarray(v) if isinstance(v,np.ndarray) else v for k,v in host.items()}
                    sync()
                    uploaded = perf_counter()
                    result = contractions(cp, device)
                    sync()
                    computed = perf_counter()
                    gpu = {k: cp.asnumpy(v) for k,v in result.items()}
                    sync()
                    end = perf_counter()
                    row.update(upload=uploaded-t, compute=computed-uploaded,
                               download=end-computed, gpu=end-t)
                    del device, result
            errors = {k: float(np.max(np.abs(v-gpu[k]))) for k,v in cpu.items()}
            for k,v in cpu.items():
                np.testing.assert_allclose(v,gpu[k],rtol=1e-10,atol=1e-10)
            if trial:
                times.append(row)
            else:
                first = row
            size = sum(v.nbytes for v in cpu.values())
            del cpu, gpu
    info = cp.cuda.runtime.getDeviceProperties(0)
    report = dict(host=socket.gethostname(), job=os.environ.get('SLURM_JOB_ID'),
                  gpu=info['name'].decode(), numpy=np.__version__, cupy=cp.__version__,
                  blas=libraries, cpu_model=next((s.split(':',1)[1].strip() for s in
                  Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')), ''),
                  directions=len(host['df']), upload_bytes=sum(v.nbytes for v in host.values() if isinstance(v,np.ndarray)),
                  download_bytes=size, fixture_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  first=first, trials=times, max_errors=errors,
                  median_s={k:float(np.median([r[k] for r in times])) for k in times[0]})
    output.write_text(json.dumps(report,indent=2))
    print(report['median_s'])


def plot(path):
    import ultraplot as uplt
    from matplotlib.font_manager import findfont
    findfont('Arial', fallback_to_default=False)
    data = json.loads(path.read_text())
    with uplt.rc.context({'font.family':'sans-serif', 'font.sans-serif':['Arial']}):
        fig,ax = uplt.subplots(refwidth=4.8,refheight=2.8)
        for i,k in enumerate(('cpu','compute','gpu')):
            y = [1000*r[k] for r in data['trials']]
            ax.scatter(i+np.linspace(-.065,.065,len(y)), y, color='#47728a', s=15)
            ax.plot([i-.16,i+.16],[np.median(y)]*2,color='black',lw=2)
        ax.format(xticks=[0,1,2],xticklabels=['CPU','GPU compute','GPU with transfers'],
                  ylabel='Wall time per geometry (ms)',ylim=(0,None))
        for ext in ('png','pdf'):
            fig.savefig(path.with_suffix('.'+ext),dpi=180)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='action',required=True)
    for name in ('prepare','time','plot'):
        cmd = sub.add_parser(name)
        cmd.add_argument('path',type=Path)
        if name == 'time':
            cmd.add_argument('output',type=Path)
    args = p.parse_args()
    if args.action == 'prepare':
        prepare(args.path)
    elif args.action == 'time':
        time_fixture(args.path,args.output)
    else:
        plot(args.path)
