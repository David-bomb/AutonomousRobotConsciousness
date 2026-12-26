"""Опись последних снимков E-0103. Читаем размеры и места хранения тензоров.
Не выполняем код расписаний и не создаём сети, тензоры PyTorch или контексты CUDA.
"""
from collections import Counter, OrderedDict, defaultdict, deque, namedtuple
import io
import pickle
import zipfile

from evidence import BROKEN, F, OUT, W, digest, events, point, publish, read

Tensor = namedtuple("Tensor","key location shape")


class Opaque:
    def __init__(self,*args):
        pass

    def __setstate__(self,data):
        pass


def tensor(storage,offset,size,*args):
    return Tensor(storage[2],storage[3],tuple(size))


class Shapes(pickle.Unpickler):
    def persistent_load(self, item):
        assert item[0] == "storage"
        return item

    def find_class(self,module,name):
        return {("collections","OrderedDict"):OrderedDict,("collections","deque"):deque,("__builtin__","set"):set,
                ("collections","defaultdict"):defaultdict,("__builtin__","list"):list,
                ("builtins","set"):set,("torch._utils","_rebuild_tensor_v2"):tensor,
                ("torch._utils","_rebuild_tensor"):tensor}.get((module,name),Opaque)


def inspect(path, event):
    with zipfile.ZipFile(path) as archive:
        meta, = [name for name in archive.namelist() if name.endswith("/data.pkl")]
        s = Shapes(io.BytesIO(archive.read(meta))).load()
        assert all(s[k] == event[k] for k in ("commands","updates","groups")), path
        assert s.get("branch",path.parent.name) == path.parent.name
        kernels = {v.shape:name for name,v in s["net"].items()
                   if name.startswith("layers.") and name.endswith(".weight")}
        assert len(kernels)==3
        slots = s["adam"].get("state",{})
        found = []
        nonzero = []
        other = []
        for slot in slots.values():
            if "exp_avg" not in slot or "exp_avg_sq" not in slot:
                other.append(sorted(slot.keys()))
                continue
            avg, var = slot["exp_avg"],slot["exp_avg_sq"]
            assert avg.shape == var.shape and avg.location == var.location
            if avg.shape in kernels:
                assert avg.location.startswith("cuda"),path
                layer = kernels[avg.shape]
                found.append(layer)
                payload = archive.read(meta.removesuffix("data.pkl")+"data/"+str(var.key))
                if payload.strip(b"\0"):
                    nonzero.append(layer)
        return tuple(sorted(found)),tuple(sorted(nonzero)),bool(other or not slots)


if __name__ == "__main__":
    inv = read(OUT/"inventory.json")["online"]
    last = {}
    for row in events():
        if row["event"] == "measured":
            last[(F/row["folder"]).parent.name] = row
    assert len(last)==inv["branches"]
    by_signature = defaultdict(list)
    by_method = defaultdict(Counter)
    labels = {}
    for name,e in sorted(last.items()):
        if "runs/"+name in inv["errors"]:
            assert name == BROKEN
            labels[name] = "damaged"
        else:
            found,nz,unknown = inspect(F/"runs"/name/"state.pt",e)
            tag = ",".join(k.split(".")[1] for k in found) if found else "none"
            if len(nz)!=len(found):
                tag += "_nonzero_" + ",".join(k.split(".")[1] for k in nz)
            if unknown:
                tag += "_other"
            labels[name] = tag
        by_signature[labels[name]].append(name)
        by_method[e["config"]["method"]][labels[name]] += 1
    referenced = {k:labels[point(k).parent.name] for k,v in W.items() if v.get("track")}
    native = read(OUT/"chain.json")["native_bank"]["branches"]
    source_labels = Counter(labels[k] for k in native)
    result = dict(events=digest(F/"events.jsonl"), scope="last online state.pt per measured branch, E-0103",
                  counts={k:len(v) for k,v in by_signature.items()}, by_method=by_method,
                  named=referenced, native_bank=source_labels, branches=by_signature)
    print(result["counts"], referenced, source_labels, dict(by_method))
    publish("optimizer_scope.json",result,__file__)
