"""Check the archive created with extension discovery disabled in release CI."""

from pathlib import Path, PurePosixPath
import runpy
import sys
import tarfile


def check(archive):
    version = runpy.run_path("pyqed/_version.py")["__version__"]
    root = f"pyqed-{version}"
    with tarfile.open(archive) as tar:
        paths = {PurePosixPath(name).relative_to(root) for name in tar.getnames()}
        for member in tar.getmembers():
            if member.isfile() and member.name.endswith(".py"):
                compile(tar.extractfile(member).read(), member.name, "exec")
    required = {PurePosixPath("examples/quickstart.py"), PurePosixPath("pyqed/_version.py")}
    for pattern in (
        "qchem/mp/__init__.py", "mps/autompo/__init__.py", "qchem/*.cpp", "qchem/*.pyx", "qchem/*.hpp", "qchem/mcscf/schur_gpu.cu",
        "linalg/*.cpp", "linalg/*.hpp", "mps/*.cpp", "mps/nonabelian/*.cpp",
        "mps/nonabelian/*.hpp", "mps/nonabelian/*.pyx", "mps/nonabelian/*.pxi",
        "ldr/_kernels.cpp", "heom/_heom_cpp.cpp", "letta/_*cpp.cpp",
    ):
        matches = set(Path("pyqed").glob(pattern))
        if not matches:
            raise SystemExit(f"No matching source files for {pattern}")
        required.update(matches)
    missing = sorted(str(path) for path in required - paths)
    if missing:
        raise SystemExit(f"Missing distribution sources {missing}")
    for path in paths:
        name = path.name.lower()
        if "gugroup" in name or ("bing" in name and "mac" in name) or path.suffix in {".so", ".dylib", ".pyd", ".o"}:
            raise SystemExit(f"Unexpected distribution file {path}")


if __name__ == "__main__":
    check(sys.argv[1])
