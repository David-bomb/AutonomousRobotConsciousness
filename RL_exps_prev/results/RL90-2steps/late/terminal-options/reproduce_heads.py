"""Refit numerical heads from their archived arrays without modifying frozen assets."""
import importlib,json,shutil,tempfile
from pathlib import Path
from banks import HERE,save
from common import torch

def main():
    order=[('teach','teacher-data.npz','teacher-head.pt'),('fit_value','terminal-value-data.npz','terminal-value.pt'),('fit_actor','hybrid-data.npz','hybrid-head.pt'),('fit_risk','risk-data.npz','risk-head.pt')];results={}
    with tempfile.TemporaryDirectory(prefix='late-terminal-refit-') as tmp:
        folder=Path(tmp)
        for module,data,name in order:
            shutil.copy2(HERE/data,folder/data);m=importlib.import_module(module);old=m.HERE;m.HERE=folder
            try:m.fit()
            finally:m.HERE=old
            predicted=torch.load(folder/name,map_location='cpu',weights_only=True)['weights'];original=torch.load(HERE/name,map_location='cpu',weights_only=True)['weights']
            delta=max(float((predicted[k]-original[k]).abs().max()) for k in original);results[name]=dict(tensors=len(original),max_absolute_difference=delta,exact=all(torch.equal(v,predicted[k]) for k,v in original.items()))
    save(HERE/'refit-audit.json',results);print('weight reproduction',results,flush=True)
if __name__=='__main__':main()
