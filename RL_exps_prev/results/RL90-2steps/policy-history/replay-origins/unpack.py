from pathlib import Path
from zipfile import ZipFile

def extract(root,name,allowed):
    with ZipFile(root/name) as z:
        assert z.testzip() is None
        for k in z.namelist():
            parts=Path(k).parts;assert len(parts)>1 and parts[0] in allowed
            p=(root/k).resolve();assert p.is_relative_to(root);data=z.read(k)
            if p.exists():assert p.read_bytes()==data
            else:p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
if __name__=="__main__":
    root=Path(__file__).resolve().parent
    extract(root,"inputs.zip",{"inputs"})
    extract(root,"raw.zip",{"pilot","fit-terminal","fit-fields","cal-terminal","cal-fields","external","service-panel","trips-pick","trips-hold-1","trips-hold-2"})
