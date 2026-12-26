"""A strict process profile for reproducible Navigator training on this CUDA stack."""
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
ORIGINAL = HERE.parent / "E-0102"
PAIRED = HERE.parent / "E-0104"
WORKSPACE = ":4096:8"


def guard(event, args):
    if event not in {"open","os.listdir","os.scandir","os.walk","os.remove","os.rename"}:
        return
    for value in args[:2] if event == "os.rename" else args[:1]:
        if not isinstance(value, (str, bytes)):
            continue
        name = os.path.abspath(os.fsdecode(value)).lower().replace("\\","/")
        if any(s in name for s in ("/maze/datasets", "diverse-100", "validation-100", "/e-0020",
                                   "owner-test-", "/official", "/validation", "/e-0102/result.json",
                                   "/e-0102/verification.json")):
            raise PermissionError(name)
        writing = event in ("os.remove", "os.rename") or (
            event=="open" and args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))
        if writing and name.startswith(PROJECT.as_posix().lower()+"/") and not name.startswith(
                HERE.as_posix().lower()+"/"):
            raise PermissionError(name)


def prepare(mode="strict"):
    if not __debug__ or mode not in ("legacy", "cudnn", "strict"):
        raise ValueError("Invalid execution mode")
    if "torch" in sys.modules:
        raise RuntimeError("Start a fresh process. Configure cuBLAS before importing torch.")
    sys.addaudithook(guard)
    sys.path.insert(0,str(ORIGINAL))
    if mode == "strict":
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = WORKSPACE
    import numpy as np
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    if mode == "strict":
        torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = mode != "legacy"
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(1)
    from paired_curriculum import course
    from common import SEED
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    return torch


def profile(torch):
    import numpy as np
    return dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                gpu=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()),
                driver=subprocess.check_output(["nvidia-smi","--query-gpu=driver_version",
                                                "--format=csv,noheader"],text=True).strip(),
                workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                deterministic=torch.are_deterministic_algorithms_enabled(),
                warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
                cudnn_deterministic=torch.backends.cudnn.deterministic,
                benchmark=torch.backends.cudnn.benchmark,tf32_conv=torch.backends.cudnn.allow_tf32,
                tf32_mm=torch.backends.cuda.matmul.allow_tf32, threads=torch.get_num_threads())


def require_strict(torch):
    if (not torch.are_deterministic_algorithms_enabled() or
            torch.is_deterministic_algorithms_warn_only_enabled() or
            not torch.backends.cudnn.deterministic or torch.backends.cudnn.benchmark or
            torch.backends.cudnn.allow_tf32 or torch.backends.cuda.matmul.allow_tf32 or
            os.environ.get("CUBLAS_WORKSPACE_CONFIG") != WORKSPACE):
        raise RuntimeError("Training outside the registered CUDA profile")


def fingerprint(value):
    """Hash tensor bits, container types and scalar values, not ZIP/gzip metadata."""
    import torch
    h = hashlib.sha256()

    def add(x):
        if torch.is_tensor(x):
            h.update(str((x.dtype,tuple(x.shape))).encode())
            h.update(x.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(x,(tuple,list,set,dict)):
            h.update(f"{type(x).__name__}:{len(x)}[".encode())
            if isinstance(x,dict):
                for key in sorted(x, key=repr):
                    add(key)
                    add(x[key])
            else:
                for v in (sorted(x,key=repr) if isinstance(x,set) else x):
                    add(v)
            h.update(b"]")
        elif isinstance(x,random.Random):
            add(x.getstate())
        elif x is None or isinstance(x,(float,int,bool,str)):
            h.update(json.dumps(x,ensure_ascii=True,allow_nan=False).encode()+b";")
        else:
            raise TypeError(type(x))
    add(value)
    return h.hexdigest()
