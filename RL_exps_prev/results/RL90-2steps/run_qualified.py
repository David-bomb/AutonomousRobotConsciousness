"""Evaluate only the finalists fixed by a complete training-side selection."""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from prepare_wave3 import HERE


def run(*args):
    subprocess.run([sys.executable,"-B",*map(str,args)],check=True,
                   env={**os.environ,"RL90_GROUPED":"1"})


def evaluate(wave):
    run(HERE/f"choose_wave{wave}.py")
    reg=json.loads((HERE/f"wave{wave}-candidates.json").read_bytes())
    jobs=[]
    for family,idx in reg["candidates"]:
        jobs.append([HERE/"survey/search.py","dev","--method",family,"--ids",idx,"--count",100,"--workers",1])
        for pair in ("1,2","3,4"):
            jobs.append([HERE/"fresh_compare.py",family,"--id",idx,"--wave",wave,"--blocks",pair])
    with ThreadPoolExecutor(max_workers=3) as pool:
        future=[pool.submit(run,*job) for job in jobs]
        for item in future:
            item.result()
    run(HERE/"compare_wave6.py","--wave",wave)
    run(HERE/"register_promoted.py",wave)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("wave",type=int,choices=(6,7))
    evaluate(parser.parse_args().wave)
