import json

import numpy as np

from tools.visualizer import HeatmapMaps, load_heatmap


def _meta(**kw):
    d = {"stride": 4, "H": 32, "W": 32, "h2": 32, "w2": 32, "scale": 1.0,
         "classes": [f"c{i}" for i in range(270)], "n_classes": 270, "page_w": 32, "page_h": 32}
    d.update(kw)
    return d


def test_sparse_class_heatmaps_come_from_proposal_posteriors():
    maps = {
        "obj": np.zeros((8, 8), np.float16),
        "cand_cy": np.array([1, 3], np.int16),
        "cand_cx": np.array([2, 4], np.int16),
        "cand_obj": np.array([0.5, 0.8], np.float16),
        "cand_cls_p": np.zeros((2, 270), np.float16),
    }
    maps["cand_cls_p"][0, 5] = 0.6
    maps["cand_cls_p"][1, 7] = 0.25
    hm = HeatmapMaps(_meta(), maps)
    g5, g7 = hm.grid("cls", 5), hm.grid("cls", 7)
    assert g5.shape == (8, 8)
    assert abs(float(g5[1, 2]) - 0.5 * 0.6) < 1e-3
    assert g5[3, 4] == 0.0
    assert abs(float(g7[3, 4]) - 0.8 * 0.25) < 1e-3
    assert float(g5.max()) <= 1.0 and len(hm.png("cls", 5)) > 0
    ver = hm.grid("verified")
    assert abs(float(ver[1, 2]) - 0.3) < 1e-3 and abs(float(ver[3, 4]) - 0.2) < 1e-3


def test_padded_cells_and_candidates_are_masked():
    maps = {
        "obj": np.ones((8, 8), np.float16),
        "cand_cy": np.array([1, 5], np.int16),           # second proposal is in the padded border (h2=16 -> ch=4)
        "cand_cx": np.array([1, 5], np.int16),
        "cand_obj": np.array([0.9, 0.9], np.float16),
        "cand_cls_p": np.full((2, 270), 0.1, np.float16),
    }
    hm = HeatmapMaps(_meta(h2=16, w2=16), maps)
    assert hm.grid("obj").shape == (4, 4)
    g = hm.grid("cls", 0)
    assert abs(float(g[1, 1]) - 0.09) < 1e-3
    assert float(g[3, 3]) == 0.0 and int(hm.data()["n_cand"]) == 1


def test_dense_class_heatmaps_and_npz_roundtrip(tmp_path):
    hm_grid = np.zeros((270, 8, 8), np.float16)
    hm_grid[12, 2, 3] = 0.7
    maps = {"obj": hm_grid.max(0), "cls_dense": hm_grid}
    p = tmp_path / "m.heatmap.npz"
    np.savez_compressed(p, meta=json.dumps(_meta()), **maps)
    meta, arr = load_heatmap(p)
    hm = HeatmapMaps(meta, arr)
    assert hm.has_dense and abs(float(hm.grid("cls", 12)[2, 3]) - 0.7) < 1e-3
    assert abs(float(hm.grid("verified")[2, 3]) - 0.7) < 1e-3
