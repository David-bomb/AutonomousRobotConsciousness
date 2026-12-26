"""Append-only checkpoints. A generation becomes visible only after its receipt is durable."""
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import uuid
import zipfile


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pack(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",",":"), allow_nan=False).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def put(path, raw):
    """Single writer under a branch lock. Never replace an existing generation."""
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_name(path.name+"."+uuid.uuid4().hex+".part")
    with tmp.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    require(not path.exists(), "Existing receipt "+str(path))
    tmp.rename(path)


def bind(path, value):
    body = pack(value)
    if path.exists():
        require(path.read_bytes()==body, "Registration changed "+str(path))
    else:
        put(path,body)
    return sha(body)


def encode(state):
    import torch
    buf = io.BytesIO()
    torch.save(state,buf)
    return buf.getvalue()


def parts(state):
    from cuda_profile import fingerprint
    keys = ("net","adam","rng","queue","history","counters")
    require(set(state)==set(keys), "Incomplete state fields")
    return {k:fingerprint(state[k]) for k in keys}


def decode(body, receipt):
    import torch
    require(sha(body)==receipt["file"], "Checkpoint SHA")
    with zipfile.ZipFile(io.BytesIO(body)) as archive:
        require(archive.testzip() is None, "Storage CRC")
    state = torch.load(io.BytesIO(body),weights_only=True,map_location="cpu")
    require(parts(state)==receipt["parts"], "Inconsistent tensors, RNG, queue or counters")
    require(state["counters"]==receipt["end"], "Wrong state counters")
    require(state["queue"]["i"]==receipt["end"]["groups"], "Wrong queue offset")
    return state


ZERO = dict(groups=0,commands=0,updates=0)


@dataclass
class Frame:
    key: str
    receipt: dict
    folder: Path
    tape: object
    state: dict = None

    @property
    def end(self):
        return self.receipt["end"]


class Store:
    def __init__(self, path, branch, registration, budgets, width=4):
        self.path = path
        self.identity = dict(branch=branch, registration=registration, width=width, budgets=list(budgets))
        self.frames = []
        self.rejected = []

    def next_budget(self, parent):
        completed = parent.end["commands"] if parent else 0
        return next((v for v in self.identity["budgets"] if v>completed),None)

    def validate_segment(self, parent, budget, segment, end):
        require(budget==self.next_budget(parent) and budget is not None, "Wrong requested budget")
        start = parent.end if parent else ZERO
        g,c,u = (start[k] for k in ("groups","commands","updates"))
        require((not parent and not segment) or (parent and segment.endswith(b"\n")), "Bad segment boundary")
        for raw in segment.splitlines():
            r=json.loads(raw)
            require(c<budget and r["group"]==g+1 and len(r["rides"])==self.identity["width"],"Wrong group or budget")
            require(r["updates"]>=u and r["wins"]==sum(x["success"] for x in r["rides"]),"Update or success mismatch")
            for ride in r["rides"]:
                require(len(ride["commands"])==ride["steps"]>0 and not set(ride["commands"])-set("01234567")
                        and ride["success"]==(ride["status"]=="SUCCESS"), "Invalid recorded ride")
                c+=ride["steps"]
            require(r["commands"]==c,"Step count mismatch")
            g,u=g+1,r["updates"]
        require(end==dict(groups=g,commands=c,updates=u),"Tape counters do not match")
        tape=parent.tape.copy() if parent else hashlib.sha256()
        tape.update(segment)
        return tape

    def commit(self, state, segment, budget, interrupt=None):
        """Keep all earlier generations. A simulated failure may leave an uncommitted directory."""
        parent=self.frames[-1] if self.frames else None
        end=state["counters"]
        tape=self.validate_segment(parent,budget,segment,end)
        seq=len(self.frames)
        folder=self.path/f"{seq:06d}-{uuid.uuid4().hex[:12]}"
        folder.mkdir(parents=True,exist_ok=False)
        body=encode(state)
        receipt=dict(schema=1, **self.identity, seq=seq, folder=folder.name, parent=parent.key if parent else "",
                     budget=budget, end=end, parts=parts(state), file=sha(body), segment=sha(segment),
                     prefix=tape.hexdigest(), closed=end["commands"]>=budget)
        def save(filename, raw):
            put(folder/filename,raw)
            if interrupt==filename:
                raise InterruptedError(filename)
        save("groups.jsonl",segment)
        save("state.pt",body)
        save("receipt.json",pack(receipt))
        require(sha((folder/"groups.jsonl").read_bytes())==receipt["segment"],"Bad read-back tape")
        decode((folder/"state.pt").read_bytes(),receipt)
        key=sha(pack(receipt))
        require(sha((folder/"receipt.json").read_bytes())==key,"Bad read-back receipt")
        save("COMMIT",key.encode())
        self.frames.append(Frame(key,receipt,folder,tape))
        return self.frames[-1]

    def _inspect(self, folder, parent):
        body=(folder/"receipt.json").read_bytes()
        key=sha(body)
        require((folder/"COMMIT").read_bytes()==key.encode(),"Unconfirmed generation")
        r=json.loads(body)
        require(r["schema"]==1 and all(r[k]==v for k,v in self.identity.items()),"Different branch or configuration")
        require(r["folder"]==folder.name and r["seq"]==len(self.frames) and
                r["parent"]==(parent.key if parent else ""),"Not a child of confirmed state")
        require(r["closed"]==(r["end"]["commands"]>=r["budget"]),"Wrong budget marker")
        raw=(folder/"groups.jsonl").read_bytes()
        require(sha(raw)==r["segment"],"Different training tape")
        tape=self.validate_segment(parent,r["budget"],raw,r["end"])
        require(tape.hexdigest()==r["prefix"],"Different prefix")
        return Frame(key,r,folder,tape,decode((folder/"state.pt").read_bytes(),r))

    def recover(self, stop=None):
        """Only the complete consecutive prefix is eligible. Never apply during scanning."""
        self.frames=[]
        self.rejected=[]
        grouped={}
        for p in self.path.glob("*-*"):
            if p.is_dir() and p.name[:6].isdecimal():
                grouped.setdefault(int(p.name[:6]),[]).append(p)
        if stop is not None:
            require(stop in self.identity["budgets"], "Unknown budget")
        parent=None
        for seq in range(max(grouped,default=-1)+1):
            valid=[]
            for p in sorted(grouped.get(seq,[])):
                try:
                    valid.append(self._inspect(p,parent))
                except Exception as exc:
                    self.rejected.append((p.name,type(exc).__name__,str(exc)[:160]))
            if not valid:
                self.rejected.append(("gap",seq,"Incomplete or invalid generation"))
                break
            require(len(valid)==1, "Ambiguous competing committed generations")
            if parent:
                parent.state=None
            parent=valid[0]
            self.frames.append(parent)
            if stop is not None and parent.receipt["closed"] and parent.receipt["budget"]==stop:
                break
        if grouped and parent is None:
            raise ValueError("No complete initial generation. No legacy fallback.")
        if stop is not None:
            require(parent is not None and parent.receipt["budget"]==stop and parent.receipt["closed"],
                    "No confirmed state for this budget")
        return parent

    def restore(self, apply, stop=None):
        head=self.recover(stop)
        require(head is not None, "Missing generation. Bare legacy checkpoint refused.")
        return apply(head.state)
