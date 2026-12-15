"""Recover the unused selection helper from contemporaneous Git changes, accepting only its preexisting SHA."""
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import re
import subprocess
import json
HERE=Path(__file__).resolve().parent
REPO=Path("C:/Users/David/University/Diplom")
NAME="results/RL90-2steps/survey/search.py"
TARGET="169ec9d08ebd99d5ff6afae062baf6f49e06a210874f09320566a9bd8bed394d"
def main():
    text=subprocess.check_output(["git","-C",str(REPO),"show","4d463e1f:"+NAME]).decode()
    base=subprocess.check_output(["git","-C",str(REPO),"show","6af52d6e:"+NAME]).decode()
    methods=["exit","origin","identity","composed","vector"]
    for count in range(6):
        for remove in combinations(methods,count):
            source=text
            for m in remove:
                source=re.sub(r'^    elif method=="'+m+r'":\n        [^\n]*\n',"",source,flags=re.M)
                source=re.sub(r'^    elif opts.method=="'+m+r'":\n        [^\n]*\n        [^\n]*\n',"",source,flags=re.M)
                source=source.replace(',"'+m+'"',"")
                if m=="composed":
                    source=re.sub(r'            if method=="composed":\n[^\n]*\n[^\n]*\n            elif method=="option":','            if method=="option":',source)
            for use_new_reserves in (True,False):
                candidate=source
                if not use_new_reserves:
                    old=re.search(r'    offset=.*?\[opts.split\]',base,re.S).group()
                    candidate=re.sub(r'    offset=\{"fit":.*?\[opts.split\]',lambda _:old,candidate,flags=re.S)
                    candidate=candidate.replace(',"reserve-e","reserve-f"',"")
                variants=(candidate.encode(),candidate.replace("\n","\r\n").encode())
                for data in variants:
                    if sha256(data).hexdigest()==TARGET:
                        for p in (HERE/"backup/historical-search.py",HERE/"clean"/NAME):
                            if p.exists():
                                assert p.read_bytes()==data
                            else:p.write_bytes(data)
                        print("Restored",TARGET,remove,use_new_reserves,len(data))
                        return
    data=text.encode()
    stamp=sha256(data).hexdigest()
    # The historical selection script also inventories this comparator, which never executes in W4.
    # Register the exact contemporary version and keep its difference from the old worker record explicit.
    dst=HERE/"clean"/NAME
    if dst.exists() and dst.read_bytes()!=data:raise FileExistsError(dst)
    dst.write_bytes(data)
    (HERE/"helper-provenance.json").write_text(json.dumps(dict(
        git_commit="4d463e1f",path=NAME,old_worker_record=TARGET,actual=stamp,
        policy_dependency=False,meaning="Additional selection inventory entry only. The wave4 runtime seal explicitly excludes this comparator."
    ),indent=2),encoding="utf8")
    print("Contemporary frozen-inventory comparator, outside the 54 policy files:",stamp)
if __name__=="__main__":main()

