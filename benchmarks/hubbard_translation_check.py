"""Measure x translation of a saved reduced Hubbard MPS, including fermion signs.

This diagnoses momentum purity; it does not optimize a momentum-targeted state.
"""
import argparse
import hashlib
import inspect
import json
import pickle
from pathlib import Path
import time
import numpy as np
from pyqed.mps.nonabelian.hubbard import lattice_site_order
from pyqed.mps.nonabelian.mps import MPS
from pyqed.mps.nonabelian.orbital_transform import apply_spatial_orbital_transform


def translation_overlap(sites, lx, ly, *, max_bond=512, cutoff=1e-12):
    state = MPS.from_tensors(sites)
    order = lattice_site_order(lx, ly, ordering='snake')
    inverse_order = {site: i for i, site in enumerate(order)}
    translation = np.zeros((lx*ly, lx*ly))
    # Active translation c^dagger_(x,y) -> c^dagger_(x+1,y).
    for i, site in enumerate(order):
        x, y = site % lx, site // lx
        translation[inverse_order[((x+1) % lx) + lx*y], i] = 1
    blocks = [list(range(y*lx, (y+1)*lx)) for y in range(ly)]
    translated, info = apply_spatial_orbital_transform(
        state, translation, inverse=False, orbital_blocks=blocks,
        max_bond=max_bond, cutoff=cutoff, return_info=True)
    norm = float(np.real(state.overlap(state)))
    norm_translated = float(np.real(translated.overlap(translated)))
    value = complex(state.overlap(translated) / norm)
    return dict(tx=[value.real, value.imag], modulus=abs(value), norm=norm,
                translated_norm=norm_translated, transform=info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    data = json.loads((args.directory/'results.json').read_text())
    with (args.directory/'state.pkl').open('rb') as stream:
        sites = pickle.load(stream)
    p = data['parameters']
    tick = time.perf_counter()
    checks = [translation_overlap(sites, p['lx'], p['ly'], max_bond=cap) for cap in (256, 512)]
    difference = abs(complex(*checks[0]['tx']) - complex(*checks[1]['tx']))
    report = dict(checks=checks, cap_difference=difference, seconds=time.perf_counter()-tick,
                  state_energy=data['energy'], parameters=p,
                  source_hashes={str(path):hashlib.sha256(path.read_bytes()).hexdigest()
                                 for path in (Path(__file__), Path(inspect.getfile(apply_spatial_orbital_transform)))},
                  convention='active cdagger_(x,y) -> cdagger_(x+1,y)',
                  numerically_stable_check=(difference < 1e-8 and
                      abs(checks[-1]['translated_norm']/checks[-1]['norm']-1) < 1e-8 and
                      checks[-1]['transform']['sum_gate_discarded_weight'] < 1e-10))
    (args.directory/'translation_x.json').write_text(json.dumps(report, indent=2))
    print('TRANSLATION_X', json.dumps(report), flush=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.8, 4.4), layout='constrained')
    phase = np.linspace(0, 2*np.pi, 361)
    ax.plot(np.cos(phase), np.sin(phase), color='.7', lw=1)
    values = np.exp(-2j*np.pi*np.arange(p['lx'])/p['lx'])
    ax.plot(values.real, values.imag, 'o', color='.6', ms=4, label='Sharp momentum eigenvalues')
    actual = complex(*checks[-1]['tx'])
    expected = np.exp(-2j*np.pi*2/p['lx'])
    ax.plot(expected.real, expected.imag, 's', color='#0072B2', ms=7, label='Sharp Kₓ=2')
    ax.plot(actual.real, actual.imag, 'o', color='#D55E00', ms=8, label='DMRG translation overlap')
    ax.set(xlabel='Re ⟨Tₓ⟩', ylabel='Im ⟨Tₓ⟩', aspect='equal', xlim=(-1.2,1.2), ylim=(-1.2,1.2))
    ax.legend(loc='upper center', bbox_to_anchor=(.5,-.2), fontsize=8)
    ax.set_title(f"DMRG: |⟨Tₓ⟩|={abs(actual):.6f}")
    for extension in ('png','pdf'):
        fig.savefig(args.directory/f'translation_x.{extension}', dpi=300, bbox_inches='tight')


if __name__ == '__main__':
    main()
