from pathlib import Path
import json,hashlib
from zipfile import ZipFile
def main():
    root=Path(__file__).resolve().parent;p=root/"raw.zip";m=json.loads((root/"manifest.json").read_bytes())
    assert hashlib.sha256(p.read_bytes()).hexdigest()==m["files"][p.name]
    with ZipFile(p) as z:
        for name in z.namelist():
            dest=(root/name).resolve();assert dest.is_relative_to(root)
            blob=z.read(name)
            if dest.exists():assert dest.read_bytes()==blob
            else:
                dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(blob)
if __name__=="__main__":main()
