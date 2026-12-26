"""One BlindView to one physical action. Advisors and the A72 residual are frozen."""
from functools import lru_cache
import hashlib
from pathlib import Path
import sys
import numpy as np
from scale81 import logits

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1];A72=HERE.parent/"E-0072"
sys.path[:0]=[str(A72),str(HERE.parent/"E-0018"),str(ROOT)]
from policy_impl import Model,Policy as Advisors,BlindView,MOVES,torch,nn
START=A72/"runs/A01t-A/rl-024.pt"
START_SHA="c7cdfbbf9d9e3737b9b90813c3062208a273c07392e3ae6290a3cefea2ff4ac8"

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
@lru_cache(maxsize=1)
def frozen():
    if sha(START)!=START_SHA:raise ValueError("A72/u24 hash mismatch")
    m=Model();m.load_state_dict(torch.load(START,map_location="cpu",weights_only=True))
    return m.requires_grad_(False).eval()

class Encoder:
    def __init__(self):
        self.advisors=Advisors(frozen())
        self.encode=lru_cache(maxsize=384)(self._encode)
        self.guard=lru_cache(maxsize=384)(self._guard)
    @torch.no_grad()
    def _encode(self,v):
        if type(v) is not BlindView:raise TypeError("BlindView required")
        x=self.advisors.features(v)
        delta=frozen().adjust(torch.from_numpy(x)).squeeze(-1).numpy().copy()
        ids=np.flatnonzero(x[:,62]);g=int(x[:,58].argmax())
        return x,delta,g,ids
    @torch.no_grad()
    def _guard(self,v):
        xx,b,_,_=self.advisors.guard.inputs(v)
        return int(frozen().guard(torch.from_numpy(xx),torch.from_numpy(b)).argmax())

class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.turn=nn.Sequential(nn.Linear(64,32),nn.Tanh(),nn.Linear(32,1))
        nn.init.zeros_(self.turn[-1].weight);nn.init.zeros_(self.turn[-1].bias)
    def forward(self,x,b):
        return b+2*self.turn(x).squeeze(-1).tanh()
def fresh():
    torch.manual_seed(8104);return Head().eval()
def probabilities(z,support):
    # Masked, on-policy exploration over distinct physical proposals.
    return .90*(z/.8).softmax(-1)+.10*support/support.sum(-1,keepdim=True)

class Policy:
    def __init__(self,c,head=None,encoder=None):
        self.c=np.float32(c);self.head=head
        self.encoder=Encoder() if encoder is None else encoder
    @torch.no_grad()
    def decide(self,v):
        x,d,g,ids=self.encoder.encode(v);b=logits(d,g,ids,self.c)
        z=b if self.head is None else self.head(torch.from_numpy(x),torch.from_numpy(b)).numpy()
        return int(z.argmax()),g,len(ids)
    def __call__(self,v):return MOVES[self.decide(v)[0]]

def save_bundle(path,head,c):
    import io
    buf=io.BytesIO()
    torch.save(dict(head={k:v.detach().cpu() for k,v in head.state_dict().items()},scale=float(np.float32(c)),frozen_sha=START_SHA),buf)
    path.write_bytes(buf.getvalue())
def unpack(path):
    data=torch.load(path,map_location="cpu",weights_only=True)
    if data["frozen_sha"]!=START_SHA:raise ValueError("Wrong advisor basis")
    h=Head();h.load_state_dict(data["head"])
    return h.eval(),float(data["scale"])
def load_policy(weights_path):
    torch.set_num_threads(1);h,c=unpack(weights_path);return Policy(c,h)
