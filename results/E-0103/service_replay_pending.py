"""Проверка уже измеренных снимков штатным replay_leader.replay на CPU.

Работает только с каталогами runs текущей фазы E-0103. Диспетчер обходит
их с начала. Берём папки с конца, оставляя первые шесть ему. Перед переходом
он по-прежнему проверяет все квитанции. Запускать по одному экземпляру.
"""
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
import argparse
from journal_io import rows as lines
import json

ROOT = Path(__file__).resolve().parent
RECEIPT = "dev-native-cpu-replay.json"


def init():
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    import replay_leader


def verify(folder):
    import torch
    from replay_leader import replay, digest
    with torch.inference_mode():
        record = replay(folder)
    assert record["n"] == 100 and record["dev"] == 49 and record["all_records_equal"]
    assert record["weights"] == digest(folder / "weights.pt")
    assert record["tape"] == digest(folder / "dev/rides.json")
    return folder.relative_to(ROOT).as_posix(), record["commands"]


def read(path):
    return json.loads(path.read_bytes())


def candidate_set(phase):
    assert not (ROOT / "verified-target.json").exists() and phase >= 195
    roster = read(ROOT / "phase-roster.json")
    marker = roster[phase - 1][1]
    changes = list(lines(ROOT / "queue-upgrade/transitions.jsonl"))
    assert changes[-1]["marker"] == marker and changes[-1]["event"] in ("begin", "end")
    start = max(x["time"] for x in changes if x["marker"] == marker and x["event"] == "begin")
    cutoff = changes[-1]["time"] if changes[-1]["event"] == "end" else "Z"
    folders = set()
    for x in lines(ROOT / "events.jsonl"):
        if (start <= x["time"] <= cutoff and x["event"] == "measured" and x["dev"] == 49
                and x["folder"].startswith("runs/")):
            folder = ROOT / x["folder"]
            assert folder.parent.parent == ROOT / "runs" and folder.name.isdigit()
            assert read(folder / "summary.json")["weights"] == x["weights"]
            folders.add(folder)
    ordered = [f.parent for f in (ROOT / "runs").glob("*/*/summary.json") if f.parent in folders]
    assert set(ordered) == folders
    return ordered


def confirmed(folder):
    from replay_leader import checked_receipt
    path=folder/RECEIPT
    if not path.exists():
        return False
    point=read(folder/"summary.json")
    if point["dev"]!=49:
        raise ValueError(f"Wrong replay candidate at {folder}")
    checked_receipt(folder,point,read(path))
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", type=int)
    parser.add_argument("--workers", type=int, default=3, choices=(1, 2, 3, 4))
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    folders = candidate_set(args.phase)
    pending=[]
    invalid=[]
    for p in folders:
        try:
            if not confirmed(p):
                pending.append(p)
        except (ValueError,KeyError,TypeError,FileNotFoundError):
            invalid.append(p)
    if invalid:
        print("invalid receipts",len(invalid),flush=True)
        if not args.list:
            raise ValueError(f"Invalid replay receipt at {invalid[0]}")
        pending.extend(invalid)
    print("phase", args.phase, "confirmed", len(folders)-len(pending), "of", len(folders), flush=True)
    if args.list or len(pending) <= 6:
        return
    active, n, commands = set(), 0, 0
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init) as pool:
        while True:
            pending = [p for p in pending if not confirmed(p)]
            while len(active) < args.workers and len(pending) > 6 and not (ROOT / "verified-target.json").exists():
                active.add(pool.submit(verify, pending.pop()))
            if not active:
                break
            done, active = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                folder, count = future.result()
                n += 1
                commands += count
                print(n, count, folder, flush=True)
    print("Finished CPU verification", args.phase, n, commands, flush=True)


if __name__ == "__main__":
    main()
