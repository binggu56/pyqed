"""Build a dedicated SHARC Tully executable in a new directory from upstream source."""
import argparse
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkout', type=Path)
    parser.add_argument('build_dir', type=Path)
    args = parser.parse_args()
    source = args.checkout/'source'
    hashes = {
        'input.F90': '441ae733ee0d3749a307492e8f14dcaf9420a89a7af6b7d02c9b0d58313855a2',
        'qm.f90': '9f577d305a92c6c163abb5adb68d406e1985bded4b59c84683f931c38a3981ab',
        'main.F90': '62f6bbd3b351ae621d187cf8e1285666a5ebed5ace7ae00d16f3ab92d9d9c84f',
        'electronic.f90': '1b3939d44b7fe8a23b13249ae34970c0eda066412d470b92a61ae0a9ce1c8b34',
    }
    for name, expected in hashes.items():
        if sha256((source/name).read_bytes()).hexdigest() != expected:
            parser.error(f'{name} differs from SHARC b081e29cdfaaeb00beeba201ee99e83bf9d7cff8')
    folder = args.build_dir
    shutil.copytree(source, folder, ignore=shutil.ignore_patterns('*.o', '*.mod', '*.x', 'build_info.inc'))
    body = (folder/'qm.f90').read_text()
    start = body.index('    if (printlevel>3)', body.index('  subroutine do_qm_calculations('))
    end = body.index('    ! ===============================\n    ! all quantities read', start)
    (folder/'qm.f90').write_text(body[:start] + "    include 'model.inc'\n" + body[end:])
    shutil.copy(Path(__file__).with_name('model.inc'), folder)
    # The pinned standalone driver reads this flag without initializing it.
    main_file = folder/'main.F90'
    entry = 'call read_input(traj,ctrl)'
    main_file.write_text(main_file.read_text().replace(entry, 'ctrl%army_ants = 0\n'+entry, 1))
    # The pinned EDC dispatcher skips its implemented legacy amplitude-decay branch.
    electronic = folder/'electronic.f90'
    body = electronic.read_text()
    start = body.index('    if (ctrl%decoherence==1) then', body.index('    cpre = traj%coeff_diag_s'))
    body = body[:start] + body[start:].replace('if (ctrl%decoherence==1) then',
                                              'if (abs(ctrl%decoherence)==1) then', 1)
    electronic.write_text(body)
    # Both EDC variants use the same energy parameter.
    input_file = folder/'input.F90'
    guard = "if (ctrl%decoherence==1) then\n      line=get_value_from_key('decoherence_param',io)"
    body = input_file.read_text()
    start = body.index(guard)
    input_file.write_text(body[:start] + body[start:].replace(guard, guard.replace(
        'ctrl%decoherence==1', 'abs(ctrl%decoherence)==1'), 1))
    libraries = '-framework Accelerate' if sys.platform == 'darwin' else '-llapack -lblas'
    subprocess.run(['make', 'sharc', 'USE_COMPILER=gnu', 'USE_PYSHARC=false', 'USE_LIBS=gnu',
                    'EXTRAFLAGS=-ffree-line-length-none -fallow-argument-mismatch',
                    f'LD={libraries}'], cwd=folder, check=True)


if __name__ == '__main__':
    main()
