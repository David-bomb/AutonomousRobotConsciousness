"""Local E-0113 provenance and data boundary. All input panels are explicit."""
from __future__ import annotations
import sys
import os
import datetime
import hashlib
import json
import random
import shutil
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
R = D / 'results'
TRAIN = R / 'E-0093/data/train.jsonl'
DEV = R / 'E-0018/data/dev.jsonl'
TRAIN_SHA = 'd27c18c72bc38056257a63799e0a6e30cb84efc38620d72a0f2f1f3aca01c6e2'
DEV_SHA = 'c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537'
LABELS = R / 'E-0112/checks/physical-dev/95349a399b/panel.json'
M1 = R / 'E-0103/runs/grpo-g4-axisstart49-east128-0-s95002-elite-transfer/1024/dev/rides.json'
LABEL_SHA = '85890ae6abe6a7453e3178f6d1ad2afa59136812f2f8c722192a886bf5bb8885'
M1_SHA = '5465fb6667795402c36aad30c6e235783926e69d27d3c73f07670723e57741e6'
INPUTS = {TRAIN:TRAIN_SHA, DEV:DEV_SHA, LABELS:LABEL_SHA, M1:M1_SHA}
BASE_CODE = {
    'maze/grid.py':'e0e0e0a3bc7912a2d08f68210d980cafe78aa810bd7a68bc9d57461d9661d867',
    'maze/levels.py':'6b100178a475715d90399ca3aa9cf32530981d94af2ceaa0b6467bb6a247a842',
    'maze/interface.py':'71009a026fe9825b31c66f416bd0ae7e8fa21f780d08e42ac5b1ab3d7aab662f',
    'maze/memory.py':'026f40914da9f29b687b181884c11dcd1ba521a8b8aa06b4292e90f1bdb67b57',
    'maze/environment.py':'1c735a6ea91ef7bbcf68f17487974c42a35dc06f2fd53b2a7899bf344712372b',
    'maze/__init__.py':'ee2877e0075cbbf63e49e696344f9f781ea4347e2b7320c6c5659ed21d911b66',
    'results/E-0018/policy.py':'7ba3f58990515b438311ffe8f4e29a269bb67523e71633712cd5ffa7adedaa2e',
    'results/E-0096/open_field.py':'87eb8f6897b3005be35a7946aa073cc06f10b3f809d2ce78a7d4cc553f8ecdde',
    'results/E-0101/route_length.py':'53db49a12b4771f8823fd063b35e92117e65c3c54642f186aed32f8ee3909f39',
}
sys.dont_write_bytecode = True
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
sys.path[:0] = list(map(str, (HERE, D, R / 'E-0018', R / 'E-0101')))
READS = set()
ROLE = None
RESERVE = 6 * 1024 ** 3


def check(value, why):
    if not value:
        raise ValueError(why)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def native(path):
    check(path.is_relative_to(D) and '..' not in path.parts and path.resolve() == path,
          'noncanonical path ' + str(path))
    for f in (path, *path.parents):
        if f == D:
            break
        check(not f.is_junction() and not f.is_symlink(), 'redirected path ' + str(f))
    return path


def install(role):
    """Run once, before importing the environment and before reading a dataset."""
    global ROLE
    check(ROLE is None and role in ('split','test','train','monitor','dev','replay','report'), 'role')
    ROLE = role
    allowed = {'train':{TRAIN}, 'test':{TRAIN}, 'monitor':{TRAIN}, 'dev':{DEV},
               'split':{TRAIN,DEV}, 'report':{LABELS,M1}, 'replay':{DEV,LABELS,M1}}[role]
    def hook(event, args):
        if event not in ('open','os.rename','os.mkdir','os.remove','os.rmdir','os.listdir',
                         'os.scandir','os.link','os.symlink','os.chdir','os.truncate'):
            return
        for x in args[:2] if event in ('os.rename','os.link','os.symlink') else args[:1]:
            if not isinstance(x,(str,bytes)):
                continue
            p = Path(os.path.abspath(os.fsdecode(x)))
            if not p.is_relative_to(D):
                continue
            write = (event not in ('open','os.listdir','os.scandir','os.chdir') or
                     (event=='open' and args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)))
            if p.is_relative_to(HERE):
                native(p)
                if event in ('os.symlink','os.link'):
                    raise PermissionError(p)
                continue
            if write:
                raise PermissionError(p)
            if p.is_relative_to(D/'venv'):
                continue
            if p in allowed:
                native(p)
                READS.add(p)
                continue
            if p in INPUTS:
                raise PermissionError(f'{role}: {p}')
            if p.is_relative_to(R) or p.is_relative_to(D/'maze'):
                if p.suffix in ('.py','.pyc') and (
                    p.parent in (D/'maze',R/'E-0018',R/'E-0101',R/'E-0096') or
                    p.parent.name == '__pycache__' and p.parent.parent in (D/'maze',R/'E-0018',R/'E-0101')):
                    continue
                if event in ('os.listdir','os.scandir') and p in (R,D/'maze',R/'E-0018',R/'E-0101'):
                    continue
                raise PermissionError(f'{role}: {p}')
            if p.is_relative_to(D/'Articles'):
                raise PermissionError(p)
    sys.addaudithook(hook)
    for k,h in BASE_CODE.items():
        check(digest(native(D/k)) == h, 'source changed ' + k)


def data(path):
    check(path in INPUTS, 'unlisted panel')
    raw = native(path).read_bytes()
    check(sha(raw)==INPUTS[path], 'source hash ' + str(path))
    return raw


def read(path):
    return json.loads(native(path).read_bytes())


def pack(obj):
    return json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()


def put(path, value):
    """Do not overwrite any result. An incomplete publication requires a fresh attempt."""
    check(path.is_relative_to(HERE) and shutil.disk_usage(D).free > RESERVE, 'workspace or reserve')
    native(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    payload = value if isinstance(value,bytes) else pack(value)
    part = path.with_name(uuid.uuid4().hex+'.part')
    with part.open('xb') as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    check(not os.path.lexists(path), 'previously published ' + str(path))
    # This repository uses Windows. rename refuses an existing target there.
    check(os.name == 'nt', 'requires no-replace rename on Windows')
    part.rename(path)
    h = sha(payload)
    check(digest(path) == h, 'write failure ' + str(path))
    return h


def ticket(path, value):
    """Atomic claim. A corrupt claim is an error, never permission for a second ride."""
    native(path)
    check(path.is_relative_to(HERE), 'reservation outside experiment')
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as f:
        f.write(pack(value))
        f.flush()
        os.fsync(f.fileno())
    check(read(path) == value, 'short reservation')
    return digest(path)


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def setup(seed):
    import numpy as np
    import torch as t
    check(t.cuda.is_available() and __debug__ and os.environ.get('PYTHONHASHSEED')=='0','CUDA/hash profile')
    t.set_num_threads(1)
    t.use_deterministic_algorithms(True,warn_only=False)
    t.backends.cudnn.deterministic=True
    t.backends.cudnn.benchmark=False
    t.backends.cudnn.allow_tf32=False
    t.backends.cuda.matmul.allow_tf32=False
    random.seed(seed)
    np.random.seed(seed)
    t.manual_seed(seed)
    t.cuda.manual_seed_all(seed)
    return dict(gpu=t.cuda.get_device_name(),device=t.cuda.current_device(),torch=str(t.__version__),
                cuda=t.version.cuda,python=sys.version.split()[0],numpy=np.__version__,
                cudnn=t.backends.cudnn.version(),strict=t.are_deterministic_algorithms_enabled(),
                allow_tf32_mm=t.backends.cuda.matmul.allow_tf32,allow_tf32_conv=t.backends.cudnn.allow_tf32,
                workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'],threads=t.get_num_threads())


def sources(*stems):
    return {s+'.py':digest(native(HERE/(s+'.py'))) for s in ('scope113',*stems)}
