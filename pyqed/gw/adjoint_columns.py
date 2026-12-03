"""Spawn-isolated electronic columns with shared copy-on-write reference data.

Reuses the loky/joblib execution pattern of the RHF/DFT Hessian drivers.
Each worker contracts the analytic pullback against all prepared directions;
only small Hessian columns cross process boundaries. No integral workers or
BLAS pools are nested inside this stage. Equations are those of gw.adjoint.
"""
from contextlib import contextmanager
from tempfile import TemporaryDirectory
from pathlib import Path
import copy
import gc
import os
import sys
import importlib.abc
from time import perf_counter
import numpy as np

_state=None

class _IntegralImportGuard(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname=='pyscf' or fullname.startswith('pyscf.'):
            raise ImportError('Electronic-column workers use builtin PyQED integral references.')


def _initialize(path):
    global _state
    import joblib
    import torch
    from pyqed import num_workers
    from threadpoolctl import threadpool_limits
    num_workers(1);torch.set_num_threads(1)
    threadpool_limits(1)
    # Native/Torch interfaces may require writable buffers; COW keeps the
    # shared file immutable while allowing process-local workspace writes.
    sys.meta_path.insert(0,_IntegralImportGuard())
    _state=joblib.load(path,mmap_mode='c')


def _evaluate(y):
    from pyqed import num_workers
    from torch.autograd.forward_ad import dual_level
    from .adjoint import _gradients,_saved_tensors,_dot
    from .response_storage import ResponseStore,reference_scope,read,mapped_reads
    from pyqed.memory import release_free_numeric_pages
    bse,ids,directions,tangents,caches,reference,options=_state
    start=perf_counter();store=ResponseStore();diagnostics=[]
    shared=dict(store=store,reference=dict(reference),rows={})
    try:
        with dual_level(),_saved_tensors(options['storage'],max_memory=options['max_memory']),reference_scope(shared['reference'],store):
            bars,defined=_gradients(bse,ids,directions,
                **{k:v for k,v in options.items() if k!='storage'},
                _tangent=read(tangents[y]),_direction_store=store,
                _orbital=reference['adjoint_orbital_solver'],
                _workspace=shared,_response_diagnostics=diagnostics)
        gc.collect();release_free_numeric_pages()
        value=np.empty((len(bars),len(directions)))
        with mapped_reads(min(options['max_memory']*1e6/4,512*1024**2)):
            for x in range(len(directions)):
                inputs=(read(caches[x]['hcore'])[0],read(caches[x]['overlap'])[0],read(tangents[x]['v']))
                for k,bar in enumerate(bars):value[k,x]=sum(_dot(a[1],d) for a,d in zip(bar,inputs))
        return dict(column=int(y),value=value,defined=defined,diagnostics=diagnostics,
                    seconds=perf_counter()-start,pid=os.getpid(),inner_workers=num_workers(),
                    pyscf_loaded=any(k=='pyscf' or k.startswith('pyscf.') for k in sys.modules))
    finally:
        store.directory.cleanup()
        gc.collect();release_free_numeric_pages()


@contextmanager
def columns(bse,ids,directions,tangents,caches,reference,selected,workers,options):
    """Bound in-flight columns and own all process/snapshot lifetimes."""
    import joblib
    from joblib.externals.loky import ProcessPoolExecutor
    detached=copy.copy(bse)
    detached._adjoint_workspace=None;detached._first_response_cache=None
    detached.stdout=None
    detached.gw=copy.copy(bse.gw);detached.gw.stdout=None
    if detached.reference is bse.gw:detached.reference=detached.gw
    with TemporaryDirectory(prefix='pyqed-adjoint-columns-') as folder:
        path=Path(folder)/'reference.joblib'
        joblib.dump((detached,ids,directions,tangents,caches,reference,options),path,compress=0)
        env={name:'1' for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')}
        with ProcessPoolExecutor(max_workers=workers,initializer=_initialize,initargs=(str(path),),env=env) as pool:
            def stream():
                source=iter(selected);pending=[]
                for _ in range(min(workers,len(selected))):pending.append(pool.submit(_evaluate,int(next(source))))
                while pending:
                    future=pending.pop(0)
                    result=future.result()
                    y=next(source,None)
                    if y is not None:pending.append(pool.submit(_evaluate,int(y)))
                    yield result
            yield stream()
