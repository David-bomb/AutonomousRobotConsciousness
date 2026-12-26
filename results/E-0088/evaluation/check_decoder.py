"""V88-DECODE-1. Compare the registered DLL grammar to a raster oracle."""
import hashlib
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
from oracle import OUTER, Q, SIDES, distances, enumerate_rasters, fixtures, perimeter

HERE = Path(__file__).resolve().parent
AUTHOR = HERE.parent
sys.path.insert(0, str(AUTHOR))
from grammar88 import draw, paths

DELTAS = [(0, -1), (1, 0), (0, 1), (-1, 0), (1, -1), (1, 1), (-1, 1), (-1, -1)]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exhaustive(events):
    outer_road = perimeter(OUTER)
    total = {law: {event: Q(0) for event in events} for law in ("J", "M")}
    valid = invalid = 0
    for dl, dt, dr, db in product(range(2, 5), repeat=4):
        frame = dl, dt, OUTER[2] - dr, OUTER[3] - db
        if frame[2] - dl >= 3 and frame[3] - dt >= 2:
            assert frame[2] - dl < 7 or frame[3] - dt < 6
            valid += 1
            _, evidence = enumerate_rasters(OUTER, frame, events)
            for law in total:
                for name in events:
                    total[law][name] += evidence[law][name][0] / 81
        else:
            invalid += 1
            for name, (pos, neg) in events.items():
                if pos <= outer_road and outer_road.isdisjoint(neg):
                    for law in total:
                        total[law][name] += Q(1, 81)
    return valid, invalid, total


def transformed(evidence, transpose, frame):
    if transpose:
        evidence = evidence.T
    if frame:
        evidence = np.pad(evidence, 1, constant_values=1)
    return np.ascontiguousarray(evidence)


def check_paths(image, pos):
    h, w = image.shape
    road = {(int(x), int(y)) for y, x in zip(*np.nonzero(image))}
    dist = distances(road, pos)
    dxs = {}
    x, y = pos
    for a, (dx, dy) in enumerate(DELTAS):
        p = x + dx, y + dy
        if {p, (x + dx, y), (x, y + dy)} <= road:
            dxs[a] = distances(road, p)
    d, f, c = paths(image[None], y * w + x)
    assert bool(c[0]) == (len(dist) == len(road))
    for qy, qx in product(range(h), range(w)):
        q = qx, qy
        n = dist.get(q, -1)
        mask = sum(1 << a for a, ds in dxs.items() if q in ds and ds[q] + 1 == n)
        assert (n, mask) == (d[0, qy*w+qx], f[0, qy*w+qx]), (pos, q)
    return len(road)


def main():
    out = HERE / "V88-DECODE-1"
    out.mkdir(exist_ok=True)
    inputs = [AUTHOR / n for n in ("rings.cpp", "rings88.dll", "grammar88.py")]
    inputs += [HERE / "oracle.py", Path(__file__).resolve()]
    pins = {str(p): sha(p) for p in inputs}
    with (out / "initial-hashes.json").open("x", encoding="utf-8") as f:
        json.dump(pins, f, indent=2)
    events = fixtures((2, 2, 6, 4))
    events.update({"left_gap_or_frame": ({(3, 5)}, {(1, 4)}),
                   "reject_all_frames": ({(1, 1)}, set())})
    valid, invalid, expected = exhaustive(events)
    cases, rasters = [], {}
    for name, (positive, negative) in events.items():
        obs = np.zeros((9, 11), dtype=np.uint8)
        for val, group in [(1, negative), (2, positive)]:
            for x, y in group:
                obs[y, x] = val
        for frame, swap in product(range(2), repeat=2):
            e = transformed(obs, swap, frame)
            for law, original in [("J", "J"), ("I", "M")]:
                ref = expected[original][name]
                samples, data = draw(e, law, 88117, k=3, fixture=2*frame+swap)
                diff = abs(float(ref) - data["mass"])
                cases.append({"event": name, "frame": frame, "swap": swap, "law": law,
                              "expected": str(ref), "mass": data["mass"], "difference": diff,
                              "states": data["states"], "reason": data["reason"]})
                assert diff <= 1e-10 and (samples is None) == (not ref), cases[-1]
                if samples is not None:
                    for image in samples:
                        assert np.all(image[e == 2]) and not np.any(image[e == 1])
                        rasters[(image.shape, image.tobytes())] = image
    spec = np.zeros((9, 11), np.uint8)
    _, truncation = draw(spec, "J", 88117, cap=1, fixture=0)
    assert truncation["reason"] == "budget" and truncation["mass"] is None
    for i, image in enumerate(rasters.values()):
        ys, xs = np.nonzero(image)
        j = i % len(xs)
        check_paths(image, (int(xs[j]), int(ys[j])))
    diagonal = np.ones((3, 3), np.uint8)
    for wall in (None, (0, 1), (1, 0)):
        demo = diagonal.copy()
        if wall:
            demo[wall] = 0
        check_paths(demo, (0, 0))
    assert all(sha(Path(p)) == v for p, v in pins.items())
    report = {"valid_offsets": valid, "stopping_offsets": invalid, "cases": cases,
              "unique_sampled_images_path_checked": len(rasters), "explicit_diagonal_images": 3,
              "truncation": truncation, "max_abs_error": max(r["difference"] for r in cases)}
    with (out / "comparison.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(len(cases), "mass checks;", len(rasters), "path rasters; max error", report["max_abs_error"])


if __name__ == "__main__":
    main()
