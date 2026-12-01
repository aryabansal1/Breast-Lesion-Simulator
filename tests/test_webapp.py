import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
pytest.importorskip("fastapi")
pytest.importorskip("torch")
if not (ROOT / "webapp" / "model" / "model.pt").exists():
    pytest.skip("webapp/model/model.pt not present", allow_module_level=True)
sys.path.insert(0, str(ROOT / "webapp"))
import server  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

client = TestClient(server.app)


def test_options_four_electrodes():
    o = client.get("/api/options").json()
    assert [e["id"] for e in o["electrodes"]] == ["E1", "E2", "E3", "E4"]
    assert len(o["frequencies_hz"]) == 7 and len(o["measurements"]) == 7


def test_precomputed_lookup_and_detect():
    r = client.post("/api/simulate", json=dict(composition="fatty", lesion=True, shape="sphere_r7",
                                                material="carcinoma_uci", clock_hour=1.5, depth_mm=10)).json()
    assert r["status"] == "done" and r["result"]["source"] == "precomputed"
    res = r["result"]
    zl, zb = np.array(res["Z"]), np.array(res["Z_baseline"])
    assert zl.shape == (7, 7, 2) and not np.allclose(zl, zb)
    d = client.post("/api/detect", json=dict(left=res["Z"], right=res["Z_baseline"], noise=False)).json()
    healthy = client.post("/api/detect", json=dict(left=res["Z_baseline"], right=res["Z_baseline"],
                                                    noise=False)).json()
    assert 0 <= healthy["probability"] < d["probability"] <= 1
    assert np.array(d["difference_map"]).shape == (7, 7)


def test_no_lesion_and_rejected_and_bad_input():
    r = client.post("/api/simulate", json=dict(composition="dense", lesion=False)).json()
    assert r["status"] == "done" and r["result"]["Z"] == r["result"]["Z_baseline"]
    rej = client.post("/api/simulate", json=dict(composition="dense", shape="ellipsoid_9x5x5", clock_hour=9,
                                                  depth_mm=10, material="carcinoma_uci"))
    assert rej.status_code == 422 and "can't be placed" in rej.json()["detail"]
    assert client.post("/api/detect", json=dict(left=[[0, 0]], right=[[0, 0]])).status_code == 400
