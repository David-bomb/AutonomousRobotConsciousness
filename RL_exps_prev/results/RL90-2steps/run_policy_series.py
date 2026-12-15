"""Run each prospectively specified physical fit, selection and transfer step in order."""
import argparse
import os
import subprocess
import sys
from choose_wave7 import shortlist
from prepare_wave3 import HERE,SURVEY


def run(script,*args):
    subprocess.run([sys.executable,"-B",str(script),*map(str,args)],check=True)


if __name__=="__main__":
    from confirm_terminal import MODULES
    p=argparse.ArgumentParser();p.add_argument("family",choices=MODULES)
    p.add_argument("--workers",type=int,default=2);a=p.parse_args();os.environ["RL90_GROUPED"]="1"
    assert (HERE/(a.family+"-hold")/"manifest.json").is_file()
    run(SURVEY/"search.py","fit","--method",a.family,"--ids","all","--count",80,"--workers",a.workers)
    ids=",".join(map(str,shortlist(a.family)))
    run(SURVEY/"search.py","pick","--method",a.family,"--ids",ids,"--count",100,"--workers",a.workers)
    run(HERE/"confirm_terminal.py","freeze",a.family)
    run(HERE/"confirm_terminal.py","evaluate",a.family)
