"""Make dense route labels on training layouts, with a distinct layout interval for calibration."""
import ctypes as ct
from hashlib import sha256
import json

import numpy as np

from fit_spatial import SOURCE
from spatial_model import HERE, SIDE, WIDTH, byte
from directional import DX, DY

RECORD = WIDTH + SIDE * SIDE + 24
FOLDER = HERE / "field-data"


def main():
    FOLDER.mkdir(exist_ok=True)
    generate = ct.CDLL(str(HERE / "field_data.dll")).field_samples
    generate.argtypes = [ct.c_char_p, ct.c_int, ct.c_int, ct.c_int, ct.c_uint32, ct.c_int, ct.c_int, byte]
    generate.restype = ct.c_int
    rows = SOURCE.read_bytes().splitlines()
    stats = {}
    for split, left, right, repetitions in [("fit", 1050, 4050, 22), ("check", 8350, 8550, 14)]:
        data = np.empty((7 * repetitions, RECORD), np.uint8)
        accepted = 0
        path = FOLDER / (split + ".bin")
        temp = path.with_suffix(".partial")
        with temp.open("wb") as writer:
            for idx, line in enumerate(rows[left:right]):
                row = json.loads(line)
                grid = row["grid"]
                seed = int(row["geometry"][:8], 16) ^ 112825
                n = generate("".join(grid).encode(), len(grid[0]), len(grid), int(row["tier"][1]) - 1,
                             seed, repetitions, len(data), data)
                assert 0 <= n <= len(data)
                if n:
                    fields = data[:n, WIDTH:-24].reshape(n, SIDE, SIDE)
                    assert (fields[:, SIDE//2, SIDE//2] == 63).all()
                    costs = data[:n, -24:].reshape(n, 8, 3)
                    for a, (dx, dy) in enumerate(zip(DX, DY)):
                        adjacent = fields[:, SIDE//2 + dy, SIDE//2 + dx]
                        allowed = costs[:, a, 0] < 255
                        assert np.all(adjacent[allowed] & 1)
                        if not dx or not dy:
                            assert np.array_equal((adjacent & 1) != 0, allowed)
                    writer.write(data[:n].tobytes())
                    accepted += n
                if (idx + 1) % 500 == 0:
                    print(split, idx + 1, accepted, flush=True)
        temp.replace(path)
        stats[split] = dict(range=[left, right], layouts=right-left, states=accepted,
                            sha256=sha256(path.read_bytes()).hexdigest())
    (HERE / "field-samples.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
