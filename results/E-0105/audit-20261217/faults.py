"""Контрольные повреждения в RAM. Никаких обновлений параметров и симуляции."""
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import gzip
import io
import json
import pickle
import struct
import sys
import tempfile
import zipfile
import zlib

from evidence import BROKEN, E, F, Q, checked, digest, point, publish, read

import torch
import resume_guard
import block_restore as br

sys.path.insert(0, str(E))
from cuda_profile import fingerprint

torch.set_num_threads(1)


def flip_moment(raw, tensor):
    """Поменять один младший бит одного ненулевого float32. Контрольную сумму не менять."""
    payload = tensor.contiguous().numpy().tobytes()
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        assert archive.testzip() is None
        entry, = [v for v in archive.infolist() if v.file_size == len(payload) and archive.read(v) == payload]
        assert entry.compress_type == zipfile.ZIP_STORED
    pos = entry.header_offset
    n, m = struct.unpack_from("<HH", raw, pos+26)
    num = int(tensor.abs().reshape(-1).argmax())
    assert tensor.dtype == torch.float32 and tensor.flatten()[num] != 0
    buf = bytearray(raw)
    offset = pos+30+n+m+num*4
    buf[offset] ^= 1
    with zipfile.ZipFile(io.BytesIO(buf)) as archive:
        assert archive.testzip() == entry.filename
    return bytes(buf), entry.filename, offset


def m1():
    folder = point("M1")
    cfg = read(folder/"config.json")["config"]
    root = folder.parent
    source = root/"state.pt"
    before = digest(source)
    receipt, = [v for v in Q["E0103"]["leaders"] if v["name"] == "M1"]
    assert before == receipt["state"]
    real_load = torch.load
    clean = resume_guard.resume_state(root, cfg)
    param, = clean["adam"]["state"].keys()
    moment = clean["adam"]["state"][param]["exp_avg"]
    bad, storage, offset = flip_moment(source.read_bytes(), moment)

    def buffered(path, *args, **kwargs):
        return real_load(io.BytesIO(bad) if path == source else path, *args, **kwargs)

    # Те же проверки журнала, счётчиков и замороженной сети. Подменён только вход для загрузки.
    with patch.object(torch, "load", buffered):
        suspect = resume_guard.resume_state(root, cfg)
    diff = suspect["adam"]["state"][param]["exp_avg"] != moment
    assert diff.sum().item() == 1
    assert fingerprint(clean["net"]) == fingerprint(suspect["net"])
    assert fingerprint(clean["adam"]) != fingerprint(suspect["adam"])
    assert digest(source) == before and sha256(bad).hexdigest() != before
    return dict(control=before, copy=sha256(bad).hexdigest(), offset=offset, failed_zip_crc=storage,
                adam_slot=param, differing_exp_avg=1, net_equal=True, resume_state_accepted=True,
                file_on_disk_unchanged=True, loader=digest(F/"resume_guard.py"))


def block():
    # Смоделировать момент после последней записи состояния, до публикации train-result.
    root = E/"A/scratch/b01"
    path = root/"state.pt.gz"
    final = root/"train-result.json"
    before = read(final)["state_sha256"]
    checked(path, before)
    s = br.load_state(path)
    saved = json.loads((root/"waves.jsonl").read_bytes().splitlines()[-1])
    assert fingerprint(s["optimizer"]) == saved["adam"]
    initial = torch.load(root.parent/"initial.pt", weights_only=True, map_location="cpu")["state"]
    model = SimpleNamespace(commands=0, updates=0, net=SimpleNamespace(state_dict=lambda:initial))
    deck = s["deck"]
    # Здесь повреждение логическое. Оба контейнера будут записаны с верными CRC.
    # Меняем первое состояние Adam в RAM, оставляя сеть, ленту, план и их привязки без изменений.
    current = s["optimizer"]["state"][0]["exp_avg"]
    current.view(torch.int32).reshape(-1)[int(current.abs().reshape(-1).argmax())] ^= 1
    tmp = io.BytesIO()
    torch.save(s, tmp)
    raw = gzip.compress(tmp.getvalue(), compresslevel=1, mtime=0)
    with zipfile.ZipFile(io.BytesIO(gzip.decompress(raw))) as archive:
        assert archive.testzip() is None
    original_open = Path.open
    real_exists = Path.exists
    original_gzip = gzip.open

    def fake_open(p, *args, **kw):
        return io.BytesIO(raw) if p == path else original_open(p, *args, **kw)

    def fake_gzip(p, *args, **kw):
        return original_gzip(io.BytesIO(raw) if p == path else p, *args, **kw)

    def resume():
        return br.resume_block(root, model, deck.current, deck.prior, 8192, variants=deck.variants)

    # Останавливаем проверку непосредственно перед применением состояния к живой сети.
    with patch.object(br, "apply_state", lambda learner, state: state):
        assert fingerprint(resume()["optimizer"]) == saved["adam"]
        with patch.object(Path, "open", fake_open), patch.object(gzip, "open", fake_gzip):
            try:
                resume()
            except ValueError as exc:
                assert "Completed block" in str(exc)
            else:
                raise AssertionError("Invalid completed state admitted")
            with patch.object(Path, "exists", lambda p: p != final and real_exists(p)):
                pending = resume()
    other = fingerprint(pending["optimizer"])
    assert other != saved["adam"] and br.initial_weights(pending["weights"]) == saved["weights"]
    checked(path, before)
    return dict(control=before, closed_rejected=True, unpublished_reaches_apply_state=True,
                saved_adam=saved["adam"], different_adam=other, gzip_and_zip_crc_ok=True,
                loader=digest(Path(br.__file__)), launcher=digest(E/"train.py"))


def damaged():
    rejected = {}
    for rel in ("A/scratch/b07", "B/scratch/b06"):
        try:
            br.load_state(E/"recovery-220405"/rel/"state.pt.gz")
        except (zlib.error, OSError, EOFError, RuntimeError) as exc:
            rejected[rel] = f"{type(exc).__module__}.{type(exc).__name__}"
    # При неверной сигнатуре PyTorch проверяет старый tar-формат во временной папке.
    # Исключаем ошибку выбора внешней временной папки из причин отказа.
    root = F/"runs"/BROKEN
    cfg = read(root/"458752/config.json")["config"]
    assert (root/"state.pt").is_file() and (root/"progress.json").is_file()
    try:
        with patch.object(tempfile, "tempdir", str(Path(__file__).parent)):
            resume_guard.resume_state(root, cfg)
    except (EOFError, RuntimeError, ValueError, pickle.UnpicklingError, KeyError) as exc:
        if isinstance(exc, KeyError):
            assert "storages" in str(exc)
        rejected[BROKEN] = f"{type(exc).__module__}.{type(exc).__name__}: {exc}"
    assert len(rejected) == 3
    return rejected


if __name__ == "__main__":
    result = dict(torch=str(torch.__version__), actual_rejections=damaged(), one_bit=m1(), logical=block())
    assert not torch.cuda.is_initialized()
    print(result)
    publish("faults-v2.json", result, __file__)
