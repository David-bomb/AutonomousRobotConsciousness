import json
from data import RUNS, sha, write


def main():
    source=RUNS/"Y01L/split.json"
    split=json.loads(source.read_text(encoding="utf-8"))
    fit,tune=[],[]
    for i,name in enumerate(split["fit"]):
        destination=tune if (i%720)%18==0 else fit
        destination.append(name)
    held=split["held"]
    if (len(fit),len(tune),len(held))!=(6800,400,800) or len(set(fit+tune+held))!=8000:
        raise ValueError("invalid split")
    out=RUNS/"Y-SPLIT0"
    out.mkdir(parents=True,exist_ok=False)
    write(out/"split.json",dict(fit=fit,tune=tune,held=held,parent=sha(source)))


if __name__=="__main__":
    main()
