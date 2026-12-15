"""Record software and immutable provenance of the supplied generator, observations and parent."""
import platform,sys
import numpy as np
import torch
from banks_delay import HERE,DIP,FAM,MAND,GEN,SOURCE,digest,save
def main():
    files=[GEN,DIP/'maze/environment.py',DIP/'maze/interface.py',DIP/'maze/memory.py',DIP/'results/RL-2steps/shared/teacher.py',FAM/'spatial-init.pt',FAM/'seal.json',FAM/'logged-trips.jsonl',FAM/'source-starts.jsonl',MAND/'first_refuel.py']
    save(HERE/'software.json',dict(python=sys.version,implementation=platform.python_implementation(),platform=platform.platform(),numpy=np.__version__,torch=torch.__version__,cuda=torch.version.cuda,device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',compiler='MSVC 2019 x64 BuildTools, options in build.cmd and build_snapshot.cmd',sha256={str(p.relative_to(DIP)).replace('\\','/'):digest(p) for p in files},large_source_sha256=digest(SOURCE),source_tree=str(DIP)))
if __name__=='__main__':main()
