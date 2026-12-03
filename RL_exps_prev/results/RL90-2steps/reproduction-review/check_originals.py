"""Verify that the original installed model files and the four retained backups still match."""
import json
from pathlib import Path
from model_bundle import digest

HERE=Path(__file__).resolve().parent
RL=Path("C:/Users/David/University/Diplom/results/RL90-2steps")


def read(path):
    return json.loads(path.read_bytes())


def main():
    receipts={
        "W9":("w9/rollback.zip","w9/original-sha256.json","archive_sha256"),
        "W6":("w6/rollback.zip","w6/reference-sha256.json","backup_sha256"),
        "W4":("w4/backup/original-w4.zip","w4/checkpoint.json","backup_sha256"),
        "W36":("w36/rollback.zip","w36/backup.json","sha256"),
    }
    verified={}
    for wave in ["W9","W6","W4","W36","W1"]:
        folder=RL/("wave"+wave[1:])
        registration=folder/"seal.json"
        seal=digest(registration)
        if seal!=read(RL/(folder.name+"-control")/"conditions.json")["seal_sha256"]:
            raise ValueError(f"Installed original release changed: {wave}")
        files=read(registration)["files"]
        for name,expected in files.items():
            if digest(folder/name)!=expected:raise ValueError(f"Installed original dependency changed: {name}")
        row=dict(original_seal=seal,installed_files_verified=len(files))
        if wave in receipts:
            backup,receipt,key=receipts[wave]
            expected=read(HERE/receipt)[key]
            if digest(HERE/backup)!=expected:raise ValueError(backup)
            row.update(backup=backup,sha256=expected,retained=True)
        else:
            receipt=read(HERE/"path-heads/rollback-removed.json")
            if (HERE/"path-heads/rollback.zip").exists() or not receipt["removed"] or receipt["seal"]!=seal:raise ValueError(wave)
            row.update(backup="path-heads/rollback.zip",sha256=receipt["backup_sha256"],retained=False)
        verified[wave]=row
    (HERE/"rollback-status.json").write_text(json.dumps(verified,indent=2)+"\n",encoding="utf8")
    print({k:v["installed_files_verified"] for k,v in verified.items()})


if __name__=="__main__":main()
