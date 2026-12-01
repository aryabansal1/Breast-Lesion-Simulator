"""Interactive demo: compose a breast + lesion, get the simulator's 4-electrode readings, run the lesion detector.

Run:  python webapp/server.py  (then open http://localhost:8000)
"""
import multiprocessing as mp
import sys
import threading
import time
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import livesim  # noqa: E402

ROOT = livesim.ROOT
from lesionnet.noise import NoiseModel, anatomy_directions  # noqa: E402
from lesionnet.pairs import pair_features  # noqa: E402
from lesionnet.train import load_ensemble  # noqa: E402

DATA = ROOT / "data" / "datasets" / "bioimpedance_v1"
MODEL = HERE / "model" / "model.pt"
SPEC = livesim.load_spec()

COMPOSITIONS = {"fatty": "Fatty (BI-RADS A)", "scattered": "Scattered fibroglandular (B)",
                "hetero": "Heterogeneously dense (C)", "dense": "Extremely dense (D)"}
MATERIALS = {"carcinoma_uci": "Carcinoma (UCI data)", "carcinoma_surowiec": "Carcinoma (Surowiec data)",
             "fibroadenoma_uci": "Fibroadenoma (benign)", "mastopathy_uci": "Mastopathy (benign)"}
SHAPES = {"sphere_r4": "Sphere, 8 mm", "sphere_r7": "Sphere, 14 mm", "ellipsoid_9x5x5": "Ellipsoid, 18 x 10 x 10 mm",
          "victre_spiculated_14": "Spiculated mass, 14 mm", "custom_sphere": "Custom sphere (choose diameter)"}

# ------------------------------------------------------------------ precomputed dataset
_t = np.load(DATA / "tensors.npz")
Z_ALL = _t["Z"]
REC_IDX = {r: i for i, r in enumerate(_t["record_id"].astype(str))}
FREQS = _t["frequency_hz"].astype(float)
MEAS = list(_t["measurement_id"].astype(str))
RECORDS = pd.read_csv(DATA / "records.csv", keep_default_na=False, na_values=[""])
REJECTED = pd.read_csv(DATA / "rejected_geometries.csv")
MDEF = pd.read_csv(DATA / "measurement_definitions.csv").set_index("measurement_id")
GRID_CLOCK = [float(x) for x in SPEC["locations"]["clock_hour"]]
GRID_DEPTH = [float(x) for x in SPEC["locations"]["depth_mm"]]

# ------------------------------------------------------------------ detector
ENS, CK = load_ensemble(MODEL)
NOISE = NoiseModel.from_dict(CK["noise"]).replace(scale_jitter=(1.0, 1.0))
_baselines = np.flatnonzero(~_t["lesion_present"])
ANAT_DIRS = anatomy_directions(Z_ALL, _t["composition"].astype(str), _baselines)
FEAT_SCALE = np.mean([m.model.feature_scale.numpy() for m in ENS.members], axis=0)
assert list(CK["measurement_id"]) == MEAS and np.allclose(CK["frequency_hz"], FREQS)


def measurement_info():
    out = []
    for m in MEAS:
        r = MDEF.loc[m]
        out.append(dict(id=m, type=r.measurement_type, inject=[r.inject_pos, r.inject_neg],
                        sense=[r.sense_pos, r.sense_neg]))
    return out


def to_pairs(Z):
    return [[[float(z.real), float(z.imag)] for z in row] for row in Z]


def from_pairs(a):
    a = np.asarray(a, float)
    if a.shape != (len(FREQS), len(MEAS), 2):
        raise HTTPException(400, f"expected {len(FREQS)} frequencies x {len(MEAS)} measurements x [re, im]")
    return a[..., 0] + 1j * a[..., 1]


class SimRequest(BaseModel):
    composition: str
    lesion: bool = True
    shape: str = "sphere_r7"
    diameter_mm: float = 10.0
    material: str = "carcinoma_uci"
    clock_hour: float = 1.5
    depth_mm: float = 10.0


def shape_spec(req):
    if req.shape == "custom_sphere":
        return dict(shape="sphere", radius_mm=req.diameter_mm / 2)
    if req.shape not in SPEC["lesion_shapes"]:
        raise HTTPException(400, f"unknown shape {req.shape}")
    return SPEC["lesion_shapes"][req.shape]


def lookup(req):
    """Precomputed (lesion, baseline) Z from the dataset if the request is on the sweep grid, else None."""
    r = RECORDS[RECORDS.composition == req.composition]
    if not req.lesion:
        base = r[~r.lesion_present.astype(str).str.lower().eq("true")]
        same = base[(base.lesion_shape_id == req.shape) & np.isclose(base.lesion_clock_hour, req.clock_hour)
                    & np.isclose(base.lesion_depth_mm, req.depth_mm)]
        b = (same if not same.empty else base).iloc[0]  # same mesh as the lesion case when on the grid
        z = Z_ALL[REC_IDX[b.record_id]]
        return z, z, b.record_id
    if (req.shape == "custom_sphere" or not any(np.isclose(req.clock_hour, GRID_CLOCK))
            or not any(np.isclose(req.depth_mm, GRID_DEPTH))):
        return None
    sel = r[(r.lesion_shape_id == req.shape) & np.isclose(r.lesion_clock_hour, req.clock_hour)
            & np.isclose(r.lesion_depth_mm, req.depth_mm) & (r.lesion_material == req.material)]
    if sel.empty:
        rej = REJECTED[(REJECTED.composition == req.composition) & (REJECTED.lesion_shape_id == req.shape)
                       & np.isclose(REJECTED.lesion_clock_hour, req.clock_hour)
                       & np.isclose(REJECTED.lesion_depth_mm, req.depth_mm)]
        if not rej.empty:
            raise HTTPException(422, f"This lesion can't be placed here: {rej.iloc[0].reason}.")
        return None
    row = sel.iloc[0]
    return Z_ALL[REC_IDX[row.record_id]], Z_ALL[REC_IDX[row.baseline_record_id]], row.record_id


# ------------------------------------------------------------------ live FEM jobs
POOL = None
JOBS = {}
POOL_LOCK = threading.Lock()


def pool():
    global POOL
    with POOL_LOCK:
        if POOL is None:
            POOL = ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context("spawn"))
    return POOL


def run_live(job_id, req):
    job = JOBS[job_id]
    t0 = time.time()
    try:
        cfg = livesim.build_config(SPEC, req.composition, shape_spec(req), req.clock_hour, req.depth_mm)
        try:
            livesim.prepare(cfg)
        except ValueError as e:
            raise RuntimeError(f"This lesion can't be placed here: {e}.") from None
        futs = {pool().submit(livesim.solve_frequency, cfg, req.material, f): i for i, f in enumerate(FREQS)}
        Zp = np.zeros((len(FREQS), len(MEAS)), complex)
        Zb = np.zeros_like(Zp)
        for fut in as_completed(futs):
            i, res = futs[fut], fut.result()
            for j, m in enumerate(MEAS):
                Zb[i, j] = complex(*res["absent"][m])
                Zp[i, j] = complex(*res["present"][m])
            job["done"] += 1
        job.update(status="done", result=dict(source="live", Z=to_pairs(Zp), Z_baseline=to_pairs(Zb),
                                              seconds=round(time.time() - t0, 1)))
    except Exception as e:  # report placement / solver errors to the UI
        job.update(status="error", error=str(e))


# ------------------------------------------------------------------ API
app = FastAPI(title="Breast Lesion Simulator demo")


@app.get("/api/options")
def options():
    return dict(compositions=COMPOSITIONS, materials=MATERIALS, shapes=SHAPES, frequencies_hz=FREQS.tolist(),
                measurements=measurement_info(), grid_clock=GRID_CLOCK, grid_depth=GRID_DEPTH,
                electrodes=[dict(id=e["id"], clock_hour=e["clock_hour"]) for e in SPEC["base"]["electrodes"]["items"]])


@app.post("/api/simulate")
def simulate(req: SimRequest):
    if req.composition not in COMPOSITIONS or (req.lesion and req.material not in MATERIALS):
        raise HTTPException(400, "unknown composition or material")
    if req.lesion and req.shape == "custom_sphere" and not 2 <= req.diameter_mm <= 30:
        raise HTTPException(400, "diameter must be 2-30 mm")
    hit = lookup(req)
    if hit is not None:
        zp, zb, rid = hit
        return dict(status="done", result=dict(source="precomputed", record_id=rid, Z=to_pairs(zp),
                                               Z_baseline=to_pairs(zb), seconds=0))
    if any(j["status"] == "running" for j in JOBS.values()):
        raise HTTPException(429, "A live simulation is already running; wait for it to finish.")
    job_id = uuid.uuid4().hex[:10]
    JOBS[job_id] = dict(status="running", done=0, total=len(FREQS), started=time.time())
    threading.Thread(target=run_live, args=(job_id, req), daemon=True).start()
    return dict(status="running", job_id=job_id, total=len(FREQS))


@app.get("/api/job/{job_id}")
def job(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(404, "unknown job")
    j = JOBS[job_id]
    return {k: v for k, v in j.items()} | dict(elapsed=round(time.time() - j["started"], 1))


class DetectRequest(BaseModel):
    left: list
    right: list
    noise: bool = True
    seed: int | None = None


@app.post("/api/detect")
def detect(req: DetectRequest):
    Zl, Zr = from_pairs(req.left)[None], from_pairs(req.right)[None]
    if not (np.isfinite(Zl).all() and np.isfinite(Zr).all()) or (np.abs(Zl) == 0).any() or (np.abs(Zr) == 0).any():
        raise HTTPException(400, "impedances must be finite and non-zero")
    if req.noise:
        rng = np.random.default_rng(req.seed)
        kw = dict(frequency_hz=FREQS, measurement_type=[m["type"] for m in measurement_info()],
                  measurement_electrodes=[sorted(set(m["inject"] + m["sense"])) for m in measurement_info()],
                  scale=np.ones(1))
        Zl = NOISE.perturb(Zl, rng, **kw)
        Zr = NOISE.perturb(Zr, rng, **kw) * NOISE.asymmetry(1, rng, FREQS, ANAT_DIRS, scale=np.ones(1))
    X = pair_features(Zl, Zr)
    p_members = 1 / (1 + np.exp(-ENS.logits(X)[:, 0]))
    p = float(p_members.mean())
    z = np.sqrt((X[0] / FEAT_SCALE) ** 2).max(0)  # per-reading difference in units of the typical healthy spread
    return dict(probability=p, flagged=p >= 0.5, members=p_members.tolist(), difference_map=z.tolist(),
                left=to_pairs(Zl[0]), right=to_pairs(Zr[0]))


@app.get("/")
def index():
    return FileResponse(HERE / "static" / "index.html")


app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")

if __name__ == "__main__":
    torch.set_num_threads(2)
    uvicorn.run(app, host="127.0.0.1", port=8000)
