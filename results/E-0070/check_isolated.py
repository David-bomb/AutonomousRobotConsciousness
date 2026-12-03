"""Registered public-API check of the no-motion convention, without any environment."""
from policy_impl import BlindView,HERE,MOVES,Policy,load_head,load_policy
from native import RUNS,save,sha
import traceback
def main():
    out=RUNS/"DP00I";out.mkdir(exist_ok=False)
    try:
        v=BlindView(("#####","#.#B#","#####"),("###","#.#","###"),(1,1),2,0,None,None,None,None)
        weights=RUNS/"DP01U/initial.pt"
        policy=load_policy(weights)
        move=policy(v)
        x,p,m,(legal,direct,cur,after,exception)=policy.encode(v)
        assert not legal.any() and exception and m.tolist()==[True]+7*[False] and move==MOVES[0]
        save(out/"summary.json",dict(actor=sha(HERE/"policy_impl.py"),weights=sha(weights),move=move.name,
            exception=exception,legal=legal.tolist(),allowed=m.tolist(),certified=0))
    except BaseException:
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8");raise
if __name__=="__main__":main()
