"""Registered reruns after the isolated-position change; compare every command."""
from native import RUNS, lines, main, read, save

if __name__=="__main__":
    for mode in ("U","C","D"):
        phase="DP01I"+mode
        main(phase)
        before={r["name"]:r for r in lines(RUNS/("DP01"+mode)/"episodes.jsonl")}
        after=lines(RUNS/phase/"episodes.jsonl")
        mismatch=[r["name"] for r in after if r!=before[r["name"]]]
        save(RUNS/phase/"exact.json",dict(maps=len(after),all_fields_exact=len(after)-len(mismatch),differences=mismatch))
        if mismatch:raise ValueError("Isolated-position correction changed supported traces")
