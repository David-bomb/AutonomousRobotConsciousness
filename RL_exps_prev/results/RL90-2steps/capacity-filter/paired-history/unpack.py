"""Restore local evidence and the permitted training input, preserving existing files."""
from hashlib import sha256
from pathlib import Path
import json
from zipfile import ZipFile

def main():
    root=Path(__file__).resolve().parent
    manifest=json.loads((root/"manifest.json").read_bytes())
    for name in ("inputs.zip","raw.zip"):
        assert sha256((root/name).read_bytes()).hexdigest()==manifest["files"][name]
        with ZipFile(root/name) as z:
            for member in z.namelist():
                dest=(root/member).resolve()
                assert dest.is_relative_to(root)
                blob=z.read(member)
                if dest.exists():assert dest.read_bytes()==blob
                else:
                    dest.parent.mkdir(exist_ok=True,parents=True)
                    dest.write_bytes(blob)
if __name__=="__main__":main()
