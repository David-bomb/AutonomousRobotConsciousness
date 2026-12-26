import hashlib
from torch import nn
from addressed85 import Model,Sequence
from common85 import output,save,torch
from native85 import build


def hashes(module):
    return {k:hashlib.sha256(v.detach().numpy().tobytes()).hexdigest() for k,v in module.state_dict().items()}


if __name__=="__main__":
    torch.set_num_threads(1)
    out=output("AP-INIT")
    torch.manual_seed(85002)
    direct=hashes(Sequence())
    torch.manual_seed(85006)
    physical=nn.Sequential(nn.Linear(32,32),nn.SiLU(),nn.Linear(32,1))
    nn.init.zeros_(physical[-1].weight)
    nn.init.zeros_(physical[-1].bias)
    expected=hashes(physical)
    for replica in range(2):
        torch.rand(73+replica)
        m=build(prepared=False) if not replica else Model()
        assert direct==hashes(m.route)
        assert expected==hashes(m.physical)
    save(out/"result.json",dict(replicas=2,route=direct,physical=expected))
