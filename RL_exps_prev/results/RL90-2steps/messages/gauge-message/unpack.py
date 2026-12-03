"""Materialize archived original observations and individual physical traces for local reproduction."""
from pathlib import Path
from zipfile import ZipFile
import hashlib
import sys

def unpack(directory):
    root=Path(directory).resolve()
    with ZipFile(root/"raw.zip") as z:
        assert z.testzip() is None
        for key in z.namelist():
            rel=Path(key);assert len(rel.parts)==2 and rel.parts[0] in ("observations","terminal","single-pick","trips-pick","trips-hold-1","trips-hold-2")
            assert rel.suffix==".json" and not rel.is_absolute()
            dst=(root/rel).resolve();assert dst.is_relative_to(root)
            data=z.read(key)
            if dst.exists():assert dst.read_bytes()==data
            else:dst.parent.mkdir(exist_ok=True);dst.write_bytes(data)
    print(root,"raw records verified",flush=True)
if __name__=="__main__":unpack(sys.argv[1] if len(sys.argv)>1 else Path(__file__).parent)
