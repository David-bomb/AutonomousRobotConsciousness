"""Rebuild the exact inference dictionary from the compressed release after git checkout."""
from hashlib import sha256
import lzma
from pathlib import Path
import shutil

HERE=Path(__file__).resolve().parent
PATH_HASH="effc395aff349818ef6ad54775ffaa0d3e7484263375db1966b72c9cb54b0b8a"
def main():
    target=HERE/"paths.bin"
    if target.exists() and sha256(target.read_bytes()).hexdigest()==PATH_HASH:return
    temp=target.with_suffix(".partial")
    with lzma.open(HERE/"paths.bin.xz","rb") as inp,temp.open("wb") as out:
        shutil.copyfileobj(inp,out)
    if sha256(temp.read_bytes()).hexdigest()!=PATH_HASH:raise ValueError("Incorrect dictionary digest")
    temp.replace(target)
if __name__=="__main__":main()
