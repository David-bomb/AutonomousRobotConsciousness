"""Rerun the published nearest fit. Use RAM for the temporary NumPy index."""
import json
import hashlib
import os
import shutil
import sys
from unittest.mock import patch
from prepare import OUT, ORIGINAL, WIT, sha, write
from w36_runtime import BRANCH, BRANCH_OUT

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
sys.path.insert(0, str(ORIGINAL))
import fit_stations as fit
import numpy as np
import torch


class RamTable(np.ndarray):
    def flush(self):
        pass


class RamIndex:
    def __getattr__(self, key):
        return getattr(np, key)

    def memmap(self, filename, *, mode, dtype, shape):
        assert mode == "w+"
        return np.empty(shape, dtype=dtype).view(RamTable)


def main():
    receipt = json.loads((OUT / "backup.json").read_bytes())
    assert sha(OUT / "rollback.zip") == receipt["sha256"]
    rebuilt = BRANCH=="rebuilt-parent"
    results = BRANCH_OUT if rebuilt else OUT
    work = results / "trained"
    work.mkdir(exist_ok=True)
    assert not (work / "nearest-fit.json").exists()
    # The original main loops over both arms. The registered specific fit has
    # no role in nearest training, and its receipt skips that unrelated arm.
    shutil.copyfile(WIT / "specific-fit.json", work / "specific-fit.json")
    if rebuilt:
        audit = json.loads((BRANCH_OUT/"sample-comparison.json").read_bytes())
        assert audit["counts"]["maps"]==7400 and audit["counts"]["dependent_maps"]==1058
        assert audit["registration"][1]["inputs"]["reference"]==json.loads((BRANCH_OUT/"runtime-inputs.json").read_bytes())["seal"]
        source = BRANCH_OUT/"samples"
        shard_rows = audit["shards"]
    else:
        source = ORIGINAL/"samples"
        shard_rows = json.loads((WIT / "training-report.json").read_bytes())["source_shards"]
    assert len(shard_rows)==148
    for row in shard_rows:
        assert sha(source / row["shard"]) == row["sha256"]
    with patch.object(fit, "HERE", work), patch.object(fit, "np", RamIndex()), patch.object(fit,"SETS",source):
        fit.main()
    result = json.loads((work / "nearest-fit.json").read_bytes())
    expected = json.loads((WIT / "nearest-fit.json").read_bytes())
    old = torch.load(WIT / "nearest-head.pt", weights_only=True)["state"]
    new = torch.load(work / "nearest-head.pt", weights_only=True)["state"]
    assert list(old) == list(new)
    if rebuilt:
        def tensor_sha(tensor):
            return hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()
        detailed={k:dict(equal=torch.equal(v,new[k]),shape=list(v.shape),old=tensor_sha(v),new=tensor_sha(new[k]),
                         largest_absolute_difference=float((v.double()-new[k].double()).abs().max()))
                  for k,v in old.items()}
        write(results/"tensor-comparison.json",detailed)
    write(results / "fit-comparison.json", dict(weights_sha256=result["sha256"],
          exact_file=result["sha256"] == expected["sha256"], equal_tensors=sum(torch.equal(v,new[k]) for k,v in old.items()),
          total_tensors=len(old), same_validation=result["validation"] == expected["validation"],
          same_report=sha(work / "training-report.json") == sha(WIT / "training-report.json"),
          selected_step=result["selected_step"], torch=torch.__version__, cuda=torch.version.cuda,
          device=torch.cuda.get_device_name(0), numpy=np.__version__))
    print((results / "fit-comparison.json").read_text())


if __name__ == "__main__":
    main()
