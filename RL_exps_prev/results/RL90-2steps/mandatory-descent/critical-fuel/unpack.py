from pathlib import Path
from zipfile import ZipFile
import hashlib,json

def main():
    root=Path(__file__).resolve().parent;m=json.loads((root/"manifest.json").read_bytes())
    for name in ("raw.zip","features.zip"):
        p=root/name;assert hashlib.sha256(p.read_bytes()).hexdigest()==m["files"][p.name]
        with ZipFile(p) as z:
            for key in z.namelist():
                dst=(root/key).resolve();assert dst.is_relative_to(root);blob=z.read(key)
                if dst.exists():assert dst.read_bytes()==blob
                else:dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(blob)
if __name__=="__main__":main()
