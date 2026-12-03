"""Replay original training trips and collect public snapshots with offline service labels."""
from common import HERE, DIP, RUN, env, step, q9, write, sha, snapshot, legal, MOVES, Status, fold
import hashlib
import json
import zipfile

def collect(row, recorded=None):
    e = env(row)
    old = (None, None)
    samples, actions = [], []
    times = {0,1,2,4,7,10,14,19,25,34,46,65,90}
    for i in range(len(recorded) if recorded else 20):
        if e.status is not Status.RUNNING:
            break
        v = e.view
        if i in times:
            truth = [[-9] * 8 for _ in "FR"]
            for a in legal(v):
                dx, dy = MOVES[a].value
                target = e.position[0] + dx, e.position[1] + dy
                for j, s in enumerate("FR"):
                    truth[j][a] = e._lengths[s][e.position] - e._lengths[s][target]
            samples.append([i, snapshot(v), old, truth])
        a = int(recorded[i]) if recorded else int(q9(v, old).argmax())
        actions.append(str(a))
        old = step(e, a)
    if recorded:
        assert "".join(actions) == recorded
    return dict(row=row, split=fold(row["geometry"]), actions="".join(actions), samples=samples, status=e.status.name)

def main():
    archive = RUN / "geodesics/geodesic-fuel/raw.zip"
    pool = DIP / "results/E-0016/sequence/spatial/large.jsonl"
    records, used = [], set()
    def add(row, recorded=None):
        name, g = row["name"], row["geometry"]
        if g in used:
            return
        used.add(g)
        file = HERE / "observations" / (name + ".json")
        if not file.exists():
            write(file, collect(row, recorded))
        records.append([name, g, fold(g), "replay" if recorded else "native20", sha(file)])
        if len(records) % 100 == 0:
            print(len(records), flush=True)
    with zipfile.ZipFile(archive) as z:
        for name in sorted(z.namelist()):
            if name.startswith("train/") and name.endswith(".json"):
                r=json.loads(z.read(name))
                add(r["row"],r["actions"])
    with pool.open(encoding="utf8") as stream:
        selection = [json.loads(line) for i,line in enumerate(stream) if 6000 <= i < 11500]
    selection.sort(key=lambda r: hashlib.sha256(("message-fit|" + r["geometry"]).encode()).digest())
    for r in selection:
        if len(records) >= 1600:
            break
        add(r)
    write(HERE / "examples.json", dict(records=records, source_archive=sha(archive), source_pool=sha(pool)))
    print("complete",len(records),flush=True)

if __name__ == "__main__":
    main()
