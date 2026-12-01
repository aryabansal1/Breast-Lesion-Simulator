"""Live FEM run for the demo: one task = one frequency, solving the lesion-free and lesion-present breast on the
same mesh (same steps as scripts/generate_dataset.py run_job). Kept free of torch so worker processes start fast."""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import copy  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from breastsim.anatomy import TUMOUR, Anatomy  # noqa: E402
from breastsim.electrodes import contact_impedance  # noqa: E402
from breastsim.fem import CEMSystem  # noqa: E402
from breastsim.materials import MaterialLibrary  # noqa: E402
from breastsim.simulate import measurement_list, prepare_side  # noqa: E402

SPEC_PATH = ROOT / "configs" / "dataset_v1.yaml"


def load_spec():
    return yaml.safe_load(SPEC_PATH.read_text())


def build_config(spec, composition, shape, clock_hour, depth_mm, s=0.55):
    cfg = copy.deepcopy(spec["base"])
    cfg["anatomy"] = dict(type="victre_npz", path=str(ROOT / spec["compositions"][composition]), side="left",
                          bilateral=False)
    t = copy.deepcopy(shape)
    if "path" in t:
        t["path"] = str(ROOT / t["path"])
    t["placement"] = dict(clock_hour=float(clock_hour), s=float(s), depth_mm=float(depth_mm))
    t["electrode_margin_mm"] = float(spec.get("electrode_margin_mm", 1.0))
    cfg["tumour"] = t
    cfg["materials"]["library"] = str(ROOT / cfg["materials"]["library"])
    return cfg


def prepare(cfg):
    """Mesh + electrodes + lesion labels. Raises ValueError if the lesion placement is rejected."""
    lib = MaterialLibrary.load(cfg["materials"]["library"])
    anat = Anatomy.from_npz(cfg["anatomy"]["path"], side="left")
    am, els, cases, trep, _, _ = prepare_side(cfg, anat, lib, lambda *a: None)
    return lib, am, els, cases, trep


def solve_frequency(cfg, material, f):
    """Returns {"absent": {meas_id: [re, im]}, "present": {...}} at frequency f (Hz)."""
    lib, am, els, cases, _ = prepare(cfg)
    ids = [e.id for e in els]
    meas = measurement_list(cfg, ids)
    current = float(cfg["measurements"]["current_a"])
    pairs = sorted({tuple(m["inject"]) for m in meas})
    inj = np.zeros((len(els), len(pairs)), complex)
    for p, (a, b) in enumerate(pairs):
        inj[ids.index(a), p] += current
        inj[ids.index(b), p] -= current
    zc = []
    for it, e in zip(cfg["electrodes"]["items"], els):
        zs = contact_impedance(it.get("contact", cfg["electrodes"]["contact"]), f)
        zc.append(zs * e.area_m2 / e.projected_area_m2 if e.projected_area_m2 > 0 else zs)
    mcfg, out, perm = cfg["materials"], {}, None
    for state, mat, labels in [("absent", None, cases["absent"]), ("present", material, cases["present"])]:
        assignment = lib.resolve_assignment(mcfg["assignment"], {TUMOUR: mat} if mat else {})
        gam, _ = lib.label_admittivity(assignment, f, policy=mcfg.get("extrapolation", "warn"))
        lut = np.zeros(int(labels.max()) + 1, complex)
        for lab, g in gam.items():
            if lab < len(lut):
                lut[lab] = g
        sysm = CEMSystem(am.mesh.nodes, am.mesh.tets, lut[labels], [e.facets for e in els], zc)
        sol = sysm.factorize(perm).solve(inj)
        perm = sysm.perm
        out[state] = {}
        for m in meas:
            U = sol.U[:, pairs.index(tuple(m["inject"]))]
            z = (U[ids.index(m["sense"][0])] - U[ids.index(m["sense"][1])]) / current
            out[state][m["id"]] = [float(z.real), float(z.imag)]
    return out
