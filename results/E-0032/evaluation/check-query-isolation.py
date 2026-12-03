"""CPU-only perturbation test on synthetic tensors, without an environment."""
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path[:0]=[str(HERE.parent),str(ROOT),str(ROOT/"results/E-0018")]
from policy_impl import Network, board, image
import torch


def main():
    torch.manual_seed(32231)
    torch.set_num_threads(1)
    net=Network()
    net.strength.fill_(1)
    pixels=torch.from_numpy(image(board(("#####","#F..#","#..R#","#?..#","#####"),(3,3)))).unsqueeze(0)
    index=torch.zeros(3,dtype=torch.long)
    points=torch.tensor([[2,2],[1,1],[3,2]])
    sensor=torch.tensor([[2.,3.],[0.,2.],[3.,0.]])
    facts=torch.ones(8)
    base=torch.zeros(8)
    measurements={}
    for mode in ("train","eval"):
        net.train(mode=="train")
        def forward(readings, count):
            emb,pool=net.layout.embed(pixels)
            raw=net.layout.read(emb,pool,index[:count],points[:count],readings[:count])[0]
            return raw,net(base,raw[1],facts)
        with torch.no_grad():
            ref,ref8=forward(sensor,3)
            modified=sensor.clone()
            modified[1:]=torch.tensor([[-1.,150.],[135.,-1.]])
            changed,changed8=forward(modified,3)
            alone,alone8=forward(sensor,1)
            modified[0]=torch.tensor([135.,-1.])
            own,own8=forward(modified,3)
        metrics={k:float(v.abs().max()) for k,v in dict(
            neighbor24=ref-changed,neighbor8=ref8-changed8,
            singleton24=ref-alone,singleton8=ref8-alone8,
            own24=ref-own,own8=ref8-own8).items()}
        assert max(metrics[k] for k in ("neighbor24","neighbor8","singleton24","singleton8"))<1e-6
        assert min(metrics["own24"],metrics["own8"])>1e-6
        measurements[mode]=metrics
    result=dict(seed=32231,device="cpu",torch=str(torch.__version__),dtype="float32",
                code=hashlib.sha256((HERE.parent/"policy_impl.py").read_bytes()).hexdigest(),
                measurements=measurements)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
