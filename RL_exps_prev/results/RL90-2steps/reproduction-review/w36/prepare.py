"""Archive and verify the W36 rollback before a new fit. Run from the Lab root."""
import hashlib
import json
from pathlib import Path
import zipfile

OUT = Path(__file__).resolve().parent
LAB = OUT.parent.parent
DIPLOM = Path("C:/Users/David/University/Diplom")
RUN = DIPLOM / "results/RL90-2steps"
WIT = RUN / "witness/specific-stations"
ORIGINAL = LAB.parent / "diplom-rl90-witness/specific-stations"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, data):
    blob = (json.dumps(data, indent=2, sort_keys=True) + "\n").encode()
    if path.exists():
        if path.read_bytes() != blob:
            raise ValueError(path)
    else:
        temp = path.with_suffix(path.suffix + ".partial")
        temp.write_bytes(blob)
        temp.rename(path)


def main():
    files = {}
    for name in ("wave36", "wave36-control", "transfer-banks-36"):
        files.update({p.relative_to(RUN).as_posix(): p for p in (RUN / name).rglob("*") if p.is_file()})
    for name in ("wave36-candidates.json", "wave36-decision.json", "transfer-runs-36.zip"):
        files[name] = RUN / name
    for name in ("nearest-head.pt", "nearest-frozen.pt", "nearest-fit.json", "freeze.json",
                 "pick-design.json", "pick-raw.zip", "hold-1-raw.zip", "hold-2-raw.zip",
                 "bank-registration.json", "source-provenance.json", "training-report.json",
                 "hold-1-summary.json", "hold-2-summary.json", "combined-summary.json",
                 "report.md", "training-routes.json.gz", "supervision-samples.zip"):
        files["witness/" + name] = WIT / name
    for name in ("nearest-replication-plan.json", "replicate_nearest.py", "compare_probe.py", "transfer_selected.py"):
        files["central/" + name] = LAB / name
    for name in ("station_policy.py", "fit_stations.py", "witness_data.py", "station_banks.py", "station_trials.py"):
        files["witness/" + name] = WIT / name
        assert sha(WIT / name) == sha(ORIGINAL / name)
    hashes = {k:sha(p) for k,p in sorted(files.items())}
    archive = OUT / "rollback.zip"
    if not archive.exists():
        temp = archive.with_suffix(".partial")
        with zipfile.ZipFile(temp, "x", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for k,p in files.items():
                z.write(p, k)
        temp.rename(archive)
    with zipfile.ZipFile(archive) as z:
        assert set(z.namelist()) == set(hashes)
        for k,h in hashes.items():
            with z.open(k) as member:
                assert hashlib.file_digest(member, "sha256").hexdigest() == h, k
    seal = json.loads((RUN / "wave36/seal.json").read_bytes())
    for k,h in seal["files"].items():
        assert sha(RUN / "wave36" / k) == h, k
    write(OUT / "backup.json", dict(sha256=sha(archive), archived=hashes,
                                      runtime=seal["files"], inputs=seal["extra_train"]))
    print("Verified rollback:", len(files), archive.stat().st_size, sha(archive), flush=True)


if __name__ == "__main__":
    main()
