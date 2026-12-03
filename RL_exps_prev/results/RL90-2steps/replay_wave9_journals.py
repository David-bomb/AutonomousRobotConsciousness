"""Rebuild the W9 legacy receipt exclusively by checking existing saved actions with the registered policies."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import wave9_journals as j
from prepare_wave3 import HERE, digest, encode, put
from prepare_wave9 import verify


def audit_map(job):
    item, inputs = job
    out = {}
    for family, row in inputs.items():
        j.replay(row, item, family)
        out[family] = j.payload_hash(row)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    verify()
    registration = digest(HERE / "wave9-candidates.json")
    journals = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for label in j.LABELS:
            maps, bank_sha = j.bank(label)
            families = j.FAMILIES if label == "dev" else (*j.FAMILIES, "wave4")
            inputs = {}
            for family in families:
                path = j.journal_path(family, label)
                raw = path.read_bytes()
                rows = [json.loads(line) for line in raw.splitlines()]
                j.check(len(rows) == len(maps), path)
                binding = j.scope(family, label, bank_sha)
                for row, item in zip(rows, maps):
                    j.identity(row, item, binding, registration)
                inputs[family] = rows
                journals[f"{family}/{label}"] = dict(scope=binding, original_file_sha256=sha256(raw).hexdigest(),
                                                       steps=sum(r["steps"] for r in rows), rows=[])
            work = [(item, {f: inputs[f][i] for f in families}) for i, item in enumerate(maps)]
            for matched in pool.map(audit_map, work):
                for family, payload in matched.items():
                    journals[f"{family}/{label}"]["rows"].append(payload)
            print(f"Verified {label}: {len(maps) * len(families)} saved tapes", flush=True)
    output = HERE / "wave9-journal-replay.json"
    put(output, encode(dict(version=1, registration=registration, journals=journals)))
    print(digest(output), flush=True)


if __name__ == "__main__":
    main()
