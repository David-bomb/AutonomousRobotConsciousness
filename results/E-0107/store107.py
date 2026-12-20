"""Whole offline generations. Validate the consecutive branch and its exact parent before any install."""
import hashlib
import random
import uuid
import numpy as np
from core107 import H,DONOR,pack,sha,read,serialize,decode,save,digest,check,SEED,pinned
from fitting107 import WIDTH,CHUNK,registered


def signatures(state):
    from cuda_profile import fingerprint
    check(set(state)=={"net","adam","rng","step","sum_loss","global_rng"},"Missing state fields")
    return {k:fingerprint(v) for k,v in state.items()}


def snapshot(torch,net,adam,rng,step,total):
    np_state=np.random.get_state()
    return dict(net=net.state_dict(),adam=adam.state_dict(),rng=rng.bit_generator.state,step=step,sum_loss=total,
        global_rng=dict(python=random.getstate(),numpy=(np_state[0],np_state[1].tolist(),*np_state[2:]),
                        cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state()))


def install(torch,net,adam,rng,state):
    net.load_state_dict(state["net"])
    adam.load_state_dict(state["adam"])
    rng.bit_generator.state=state["rng"]
    g=state["global_rng"]
    random.setstate(g["python"])
    n=g["numpy"]
    np.random.set_state((n[0],np.asarray(n[1],dtype=np.uint32),*n[2:]))
    torch.set_rng_state(g["cpu"])
    torch.cuda.set_rng_state(g["cuda"])
    check(signatures(snapshot(torch,net,adam,rng,state["step"],state["sum_loss"]))==signatures(state),"Install mismatch")


def validate(state,step):
    import torch
    check(state["step"]==step and np.isfinite(state["sum_loss"]),"Step")
    check(all(torch.isfinite(t).all() for t in state["net"].values()) and len(state["net"])==10,"Parameters")
    moments=state["adam"]["state"]
    check(len(moments)==(10 if step else 0) and all(int(v["step"])==step and torch.isfinite(v["exp_avg"]).all()
        and torch.isfinite(v["exp_avg_sq"]).all() for v in moments.values()),"Adam moments or optimizer step")
    check(state["adam"]["param_groups"][0]["lr"]==.0001,"LR")


class Store:
    def __init__(self,stream,parent=None):
        self.stream=stream
        self.root=H/"runs"/stream.label/"generations"
        self.origin=parent
        self.identity=dict(branch=stream.label,registration=registered(),native=stream.native,goal=stream.goal,
            parent_W=parent[0] if parent else "",budgets=list(stream.budgets),seed=SEED)
        check(stream.extra==bool(parent),"Wrong start")
        self.frames=[]
        self.rejected=[]
        self.head=None
        self.prefix=hashlib.sha256()

    def inspect(self,path,seq):
        raw=(path/"receipt.json").read_bytes()
        key=sha(raw)
        check((path/"COMMIT").read_bytes()==key.encode(),"Unconfirmed")
        rec=read(path/"receipt.json")
        check(rec["identity"]==self.identity and rec["folder"]==path.name and rec["seq"]==seq and
              rec["parent"]==(self.frames[-1][0] if seq else ""),"Ancestry")
        step=self.stream.start+seq*CHUNK
        check(step==rec["step"] and rec["budget"]==self.stream.budget(step) and rec["closed"]==(step in self.stream.budgets),"Wrong budget")
        data=(path/"state.pt").read_bytes()
        indices=(path/"draws.bin").read_bytes()
        losses=(path/"loss.bin").read_bytes()
        check([sha(x) for x in (data,indices,losses)]==[rec["state"],rec["draws"],rec["losses"]],"Payload SHA")
        state=decode(data)
        validate(state,step)
        check(rec["parts"]==signatures(state),"Adam, net, RNG or counters")
        prefix=self.prefix.copy()
        prefix.update(indices)
        check(rec["prefix"]==prefix.hexdigest(),"Draw prefix")
        if not seq:
            check(not indices and not losses,"Unexpected initial segment")
            if self.origin:
                check(self.origin[1]["parts"]==rec["parts"],"Wrong W28 state")
            else:
                from cuda_profile import fingerprint
                donor=decode(pinned(DONOR/"weights.pt").read_bytes())["state"]
                check(fingerprint(dict(state["net"]))==fingerprint(dict(donor)) and state["sum_loss"]==0 and
                      state["rng"]==np.random.default_rng(SEED).bit_generator.state,"Not D25 or wrong RNG")
        else:
            rng=np.random.default_rng(0)
            rng.bit_generator.state=self.head["rng"]
            predicted=np.array([self.stream.sample(rng) for _ in range(CHUNK)],dtype="<i8")
            check(predicted.shape==(CHUNK,WIDTH) and indices==predicted.tobytes() and
                  rng.bit_generator.state==state["rng"],"Sampler or RNG differs")
            if self.stream.extra:
                check((predicted[:,:48]<self.stream.n).all() and (predicted[:,48:]>=self.stream.n).all(),"Wrong split")
            total=self.head["sum_loss"]
            items=np.frombuffer(losses,dtype="<f8")
            check(len(items)==CHUNK and np.isfinite(items).all(),"Loss length")
            for loss in items:total+=float(loss)
            check(total==state["sum_loss"],"Loss prefix")
        return (key,rec,path),state,prefix

    def recover(self):
        self.frames=[]
        self.prefix=hashlib.sha256()
        self.head=None
        self.rejected=[]
        dirs={}
        for p in self.root.glob("*-*"):
            if p.is_dir() and p.name[:5].isdigit():dirs.setdefault(int(p.name[:5]),[]).append(p)
        for i in range(max(dirs,default=-1)+1):
            valid=[]
            for path in sorted(dirs.get(i,[])):
                try:valid.append(self.inspect(path,i))
                except Exception as exc:self.rejected.append([path.name,str(exc)[:155]])
            if not valid:break
            check(len(valid)==1,"Ambiguous committed states")
            frame,self.head,self.prefix=valid[0]
            self.frames.append(frame)
        check(self.head is not None,("No trusted start",self.rejected))
        return self.head

    def commit(self,state,draws,loss):
        i=len(self.frames)
        step=state["step"]
        check(step==self.stream.start+i*CHUNK,"Non-contiguous")
        folder=self.root/f"{i:05d}-{uuid.uuid4().hex[:12]}"
        folder.mkdir(parents=True,exist_ok=False)
        indices=np.asarray(draws,dtype="<i8").tobytes()
        losses=np.asarray(loss,dtype="<f8").tobytes()
        prefix=self.prefix.copy()
        prefix.update(indices)
        rec=dict(identity=self.identity,seq=i,folder=folder.name,step=step,budget=self.stream.budget(step),
            closed=step in self.stream.budgets,parent=self.frames[-1][0] if i else "",parts=signatures(state),
            draws=save(folder/"draws.bin",indices),losses=save(folder/"loss.bin",losses),
            state=save(folder/"state.pt",serialize(state)),prefix=prefix.hexdigest())
        key=save(folder/"receipt.json",pack(rec))
        for filename,expected in (("draws.bin",rec["draws"]),("loss.bin",rec["losses"]),("state.pt",rec["state"]),("receipt.json",key)):
            check(digest(folder/filename)==expected,"Read-back error")
        check(signatures(decode((folder/"state.pt").read_bytes()))==rec["parts"],"Unstable snapshot")
        save(folder/"COMMIT",key.encode())
        frame,self.head,self.prefix=self.inspect(folder,i)
        self.frames.append(frame)
        return frame


def accepted_w(stream):
    from fitting107 import Stream
    gate=read(H/"W-checked.json")
    label="W-"+stream.label.split("-")[1]
    check(gate["registration"]==registered() and gate["verified"] and gate["dev"]==digest(H/"W-dev.json"),"Missing W gate")
    expected=gate["branches"][label]
    w=Store(Stream(label,arrays=False))
    state=w.recover()
    key,r,p=w.frames[-1]
    check(key==expected["head"] and r["step"]==8192 and r["parts"]==expected["budgets"]["8192"]["parts"],"Wrong warm step")
    return (key,r,p),state
