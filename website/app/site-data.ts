const version = "1.0.0";
const tag = `pyqed-v${version}`;
const github = "https://github.com/binggu56/pyqed";
const sources = `${github}/blob/${tag}`;

export const release = {
  version,
  tag,
  python: "3.10–3.13",
  installCommand: `pip install pyqed==${version}`,
} as const;

export const paper = {
  title: "PyQED: A Python Framework for Ab Initio Geometric Quantum Dynamics",
  authors: ["Yujuan Xie", "Xiaotong Zhu", "Bing Gu"],
  journal: "Chinese Journal of Chemical Physics",
  year: 2026,
  doi: "10.1063/1674-0068/cjcp2510161",
  url: "https://doi.org/10.1063/1674-0068/cjcp2510161",
} as const;

export const softwareArchive = {
  conceptDoi: "10.5281/zenodo.21316543",
  conceptUrl: "https://doi.org/10.5281/zenodo.21316543",
  versionDoi: "10.5281/zenodo.21316544",
  versionUrl: "https://doi.org/10.5281/zenodo.21316544",
} as const;

export const links = {
  docs: "https://docs.pyqed.org/en/stable/",
  userGuide: "https://docs.pyqed.org/en/latest/guide/guide.html",
  installation: "https://docs.pyqed.org/en/stable/installation.html",
  quickstart: "https://docs.pyqed.org/en/latest/quickstart.html",
  qchem: "https://docs.pyqed.org/en/stable/qchem.html",
  namd: "https://docs.pyqed.org/en/stable/pyqed.namd.html",
  heom: "https://docs.pyqed.org/en/stable/heom.html",
  mps: "https://docs.pyqed.org/en/stable/mps.html",
  geometricDynamics:
    "https://docs.pyqed.org/en/stable/geometric_quantum_dynamics.html",
  openDynamicsGuide:
    "https://docs.pyqed.org/en/latest/guide/guide_open_dynamics.html",
  spectroscopyGuide:
    "https://docs.pyqed.org/en/latest/guide/guide_spectroscopy.html",
  developmentDocs: "https://docs.pyqed.org/en/latest/",
  benchmarks: "https://github.com/binggu56/pyqed/tree/main/benchmarks",
  benchmarkCatalog:
    "https://github.com/binggu56/pyqed/blob/main/benchmarks/catalog.json",
  h2Validation:
    "https://github.com/binggu56/pyqed/tree/main/benchmarks/h2-sto3g-rhf-pyscf",
  github,
  examples: "https://github.com/binggu56/pyqed/tree/main/examples",
  releaseExamples: `${github}/tree/${tag}/examples`,
  quickstartSource: `${sources}/examples/quickstart.py`,
  sineDvrReleaseSource: `${sources}/examples/dvr/fedvr_vs_sine_quartic.py`,
  heomSource: `${sources}/examples/heom.py`,
  ehrenfestHistoriesReleaseSource: `${sources}/examples/namd/ehrenfest_histories.py`,
  dvrGuide: "https://docs.pyqed.org/en/stable/dvr.html",
  tutorials: "https://docs.pyqed.org/en/stable/tutorials.html",
  avoidedCrossingSource:
    "https://github.com/binggu56/pyqed/blob/main/examples/namd/ldrfg_avoided_crossing.py",
  nonlinearResponseSource:
    "https://github.com/binggu56/pyqed/blob/main/pyqed/signal/sos.py",
  absorptionSource:
    "https://github.com/binggu56/pyqed/blob/main/examples/signals/absorption.py",
  autompoSource:
    "https://github.com/binggu56/pyqed/blob/main/examples/mps/autompo.py",
  dmrgscfSource:
    "https://github.com/binggu56/pyqed/blob/main/examples/qchem/dmrgscf.py",
  h3GapSource:
    "https://github.com/binggu56/pyqed/blob/main/examples/namd/h3plus_am1_meci_s1_s2_scan.py",
  h3LinkSource:
    "https://github.com/binggu56/pyqed/blob/main/examples/namd/h3plus_am1_meci_r1theta_link_scan.py",
  so2Source:
    "https://github.com/binggu56/pyqed/blob/main/examples/namd/so2_3d_sine_legendre_linked_ldr.py",
  pyrazine24Source:
    "https://github.com/binggu56/pyqed/blob/main/examples/namd/pyrazine_24mode_ldrfg.py",
  pypi: `https://pypi.org/project/pyqed/${version}/`,
  release: `${sources}/HISTORY.rst`,
  taggedSource: `${github}/tree/${tag}`,
  citation: paper.url,
  contributing:
    "https://github.com/binggu56/pyqed/blob/main/CONTRIBUTING.md",
  contributors: "https://github.com/binggu56/pyqed/graphs/contributors",
  discussions: "https://github.com/binggu56/pyqed/discussions",
  issues: "https://github.com/binggu56/pyqed/issues",
  license: "https://github.com/binggu56/pyqed/blob/main/LICENSE",
  maintainer: "https://github.com/binggu56",
} as const;
