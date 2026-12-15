"""Create checked archives for completed paired trajectories and train-only labeled observations."""
from zipfile import ZipFile, ZIP_DEFLATED
from prepare_wave3 import HERE


def pack(name,groups):
    files=[]
    for folder,pattern,count in groups:
        matches=sorted((HERE/folder).glob(pattern))
        if len(matches)!=count:raise ValueError((folder,pattern,len(matches),count))
        files.extend(matches)
    target=HERE/(name+".zip")
    if not target.exists():
        tmp=target.with_suffix(".building")
        with ZipFile(tmp,"w",compression=ZIP_DEFLATED,compresslevel=3) as z:
            for path in files:z.write(path,path.relative_to(HERE).as_posix())
        tmp.replace(target)
    with ZipFile(target) as z:
        assert len(z.namelist())==len(files)
        for path in files:assert z.read(path.relative_to(HERE).as_posix())==path.read_bytes()
    print(name,len(files),target.stat().st_size,flush=True)


if __name__=="__main__":
    pack("loss-frontier-training",[
        ("survey/loss-frontier-data/states","*.npz",2000),
        ("survey/loss-frontier-data/branches","*.npz",600),
        ("survey/loss-frontier-data/branches","*.json",600)])
    pack("full-atlas-training",[("survey/atlas-training","*.npz",6000)])
    pack("landmark-training-and-confirmation",[
        ("landmark-training","*.json",3001),("landmark-confirmation","*.json",401)])
    pack("probe-paired-runs",[("probe-central/"+n,"*.json",100) for n in ("dev","1","2","3","4")])
    pack("arrival-paired-runs",[("margin-central/"+n,"*.jsonl",5) for n in ("first","margin")])
    pack("opening-paired-runs",[("opening-central/"+n,"*.json",100) for n in ("dev","1","2","3","4")])
    if (HERE/"wave14-decision.json").exists():
        pack("origin-paired-runs",[("origin-central/"+n,"*.json",100) for n in ("dev","1","2","3","4")])
