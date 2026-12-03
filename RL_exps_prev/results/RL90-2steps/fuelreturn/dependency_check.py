from pathlib import Path
import ctypes,platform,sys
import numpy,torch
from runtime import HERE,ROOT,bank,env_for,save
from analysis_support import checksum
from fuel_policy import load
def main():
    row=bank('fit')[0];e=env_for(row);model=load();model.scores(e.view,(None,None))
    files=set()
    for module in list(sys.modules.values()):
        path=getattr(module,'__file__',None)
        if isinstance(path,(str,Path)):files.add(Path(path).resolve())
        for value in vars(module).values() if module is not None else ():
            if isinstance(value,ctypes.CDLL):
                name=getattr(value,'_name',None)
                if isinstance(name,(str,Path)) and Path(name).is_absolute():files.add(Path(name).resolve())
    selected={}
    for p in files:
        if p.is_file() and ((p.is_relative_to(ROOT) and not p.is_relative_to(ROOT/'venv')) or p.is_relative_to(HERE.parent)):
            selected[str(p)]=checksum(p)
    save(HERE/'dependency-check.json',dict(python=platform.python_version(),numpy=numpy.__version__,torch=torch.__version__,modules=selected))
if __name__=='__main__':main()
