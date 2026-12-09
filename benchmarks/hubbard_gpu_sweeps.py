"""Time synchronized resident SU(2) CUDA sweeps from a saved Hubbard singlet."""
import argparse
import json
import pickle
from pathlib import Path
from time import perf_counter

import cupy as cp
from pyqed.tensor_execution import tensor_execution
from pyqed.mps.nonabelian.hubbard import build_2d_hubbard_mpo, normalized_energy
from pyqed.mps.nonabelian.sweep import run_sweeps

def benchmark(checkpoint, output, lx=6, ly=6, passes=8, *, save_state=None, start_direction="lr", expected_initial_energy=None):
    started = perf_counter()
    with Path(checkpoint).open('rb') as f:
        sites = pickle.load(f)
    loaded = perf_counter()
    mpo = build_2d_hubbard_mpo(sites, lx, ly, hopping_t=1., onsite_u=4.)
    built = perf_counter()
    e0, norm0 = normalized_energy(sites, mpo)
    initial_checked = perf_counter()
    if expected_initial_energy is not None and abs(e0 - expected_initial_energy) > 1e-8:
        raise ValueError(f"Checkpoint energy {e0} differs from {expected_initial_energy}")
    with tensor_execution('cuda') as execution:
        cp.cuda.Device().synchronize()
        start = perf_counter()
        result = run_sweeps(sites, nsweeps=passes, mpo_factors=mpo,
            start_direction=start_direction, alternate=True,
            su2_moving_environment=mpo[0].normal_complementary_owner,
            max_bond=79, max_bond_mode='states', cutoff=1e-10,
            local_solver_kwargs=dict(tol_residual=1e-7, max_space=96, itermax=500),
            verbose=1)
        cp.cuda.Device().synchronize()
        swept = perf_counter()
        elapsed = swept - start
        assert execution.operations['resident_su2_half_sweeps'] == passes
    energy, norm = normalized_energy(result['sites'], mpo)
    verified = perf_counter()
    rank = max(sum(q.irrep.dim*d for q,d in s.legs[2].dims.items()) for s in result['sites'][:-1])
    residual = max(u['local_objective']['residual'] for h in result['history'] for u in h['updates'])
    record = dict(seconds=elapsed, initial_energy=e0, initial_norm=norm0, energy=energy,
        norm=norm, maxdim=rank, max_residual=residual, history=[h['energy'] for h in result['history']],
        execution=execution.snapshot())
    assert rank <= 79 and residual <= 1e-7 and abs(norm-1) < 1e-8
    assert abs(energy-result['best_energy']) < 1e-8
    save_start = perf_counter()
    if save_state is not None:
        with Path(save_state).open("wb") as stream:
            pickle.dump(result["sites"], stream)
    saved = perf_counter()
    record["passes"] = [dict(direction=h["direction"], seconds=h["seconds"], energy=h["energy"])
                        for h in result["history"]]
    record["timings"] = dict(load=loaded-started, build=built-loaded,
        initial_expectation=initial_checked-built, device_setup=start-initial_checked,
        solver=elapsed, final_expectation=verified-swept, checks=save_start-verified,
        save=saved-save_start, total=saved-started)
    Path(output).write_text(json.dumps(record,indent=2))
    print(json.dumps(record),flush=True)
    return record

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("lx", type=int, nargs="?", default=6)
    parser.add_argument("ly", type=int, nargs="?", default=6)
    parser.add_argument("passes", type=int, nargs="?", default=8)
    parser.add_argument("--expected-initial-energy", type=float)
    parser.add_argument("--save-state", type=Path)
    parser.add_argument("--start-direction", choices=("lr", "rl"), default="lr")
    benchmark(**vars(parser.parse_args()))
