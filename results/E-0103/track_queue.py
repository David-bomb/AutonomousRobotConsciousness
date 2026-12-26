"""Сверка лидера после каждого нового измерения и последовательный старт зафиксированной пары."""
import argparse
import time

import torch

from leader_transfer import main as transfer
from protocol import HERE, read
from replay_leader import replay
from retry_report import main as update_table


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--after-mean",action="store_true")
    args=parser.parse_args()
    if args.after_mean:
        from anchored_grpo import main as execute
        predecessor="mean-transfer/complete.json"
        completion="anchored-grpo/complete.json"
    else:
        execute=transfer
        predecessor="retention-course/complete.json"
        completion="leader-transfer/complete.json"
    torch.set_num_threads(1)
    previous=None
    reviewed=set()
    while True:
        points=sorted((HERE/"runs").glob("*/*/summary.json"))
        assessed=sorted((HERE/"runs").glob("*/*/train-720/result.json"))
        signature=len(points),len(assessed)
        if signature!=previous:
            rows=[(read(file)["dev"],file.parent) for file in points]
            best=max(score for score,folder in rows)
            with torch.inference_mode():
                for score,folder in rows:
                    if score==best and folder not in reviewed:
                        proof=replay(folder)
                        reviewed.add(folder)
                        print("greedy dev replay",folder.relative_to(HERE),proof["dev"],proof["commands"],flush=True)
            update_table()
            previous=signature
        if (HERE/"verified-target.json").exists():
            return
        if (HERE/predecessor).exists():
            if not (HERE/completion).exists():
                execute()
                previous=None
                continue
            return
        time.sleep(20)


if __name__=="__main__":
    main()
