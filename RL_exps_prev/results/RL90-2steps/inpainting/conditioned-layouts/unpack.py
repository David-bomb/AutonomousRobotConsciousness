from pathlib import Path
from zipfile import ZipFile
import sys

def extract(root,archive,folders):
    root=Path(root).resolve()
    with ZipFile(root/archive) as z:
        assert z.testzip() is None
        for key in z.namelist():
            p=Path(key);assert len(p.parts)==2 and p.parts[0] in folders and not p.is_absolute()
            dst=(root/p).resolve();assert dst.is_relative_to(root);data=z.read(key)
            if dst.is_file():assert dst.read_bytes()==data
            else:dst.parent.mkdir(exist_ok=True);dst.write_bytes(data)
if __name__=="__main__":
    root=Path(__file__).resolve().parent
    extract(root,"raw.zip",("terminal","return-fields","validation","trips-pick","trips-hold-1","trips-hold-2"))
    extract(root,"training-inputs.zip",("fresh",))
