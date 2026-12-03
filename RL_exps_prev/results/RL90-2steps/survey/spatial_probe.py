"""Service-direction accuracy on held-out training geometries, split by physical decision difficulty."""
import json
import numpy as np
import torch
from spatial_model import Spatial,HERE,WIDTH,SIDE

def main():
    torch.set_num_threads(1);device="cuda" if torch.cuda.is_available() else "cpu"
    model=Spatial().to(device).eval()
    state=torch.load(HERE/"spatial.pt",map_location=device,weights_only=True)
    model.load_state_dict(state)
    data=np.memmap(HERE/"spatial-data/validation.bin",mode="r",dtype=np.uint8).reshape(-1,WIDTH+8)
    counts={}
    with torch.inference_mode():
        for start in range(0,len(data),256):
            block=np.array(data[start:start+256])
            x=torch.from_numpy(block[:,:WIDTH]).to(device);y=block[:,WIDTH:]
            z=model(x).softmax(-1)[:,:,0].cpu().numpy()
            ok=y!=3;pred=np.where(ok,z,-1.).argmax(1)
            hit=y[np.arange(len(y)),pred]==0
            s=block[:,SIDE*SIDE:WIDTH].astype(int)-100
            slack=np.where(s[:,24]==0,s[:,22],2*s[:,23]-1)-s[:,10]
            partitions={"all":np.ones(len(y),bool),"junction":ok.sum(1)>=3,
                        "critical":slack<=2,"critical_junction":(slack<=2)&(ok.sum(1)>=3),
                        "initial":s[:,12]==3,"initial_critical":(s[:,12]==3)&(slack<=2)}
            for key,active in partitions.items():
                n,k=counts.get(key,(0,0));counts[key]=[n+int(active.sum()),k+int(hit[active].sum())]
    (HERE/"spatial-probe.json").write_text(json.dumps(counts,indent=2),encoding="utf8")
    print(counts)
if __name__=="__main__":main()
