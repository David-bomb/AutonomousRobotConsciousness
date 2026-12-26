from common import HERE,SURVEY,RUN,DIP,read,write,sha
def main():
    own="common.py model.py branches.py fit.py autonomous.py plan.md banks.json registration.json pre_freeze.py".split()
    parents=[*(SURVEY/k for k in ("walk_grammar.py","walk_grammar.dll","walk-turns.bin","walk-grammar-rank.npz","fuel_walk_policy.py","fuel_walks.dll","fuel_gate.py")),
        RUN/"wave9/seal.json",RUN/"origin/arrival-arbitration/sources.py",DIP/"maze/environment.py"]
    doc=dict(files={k:sha(HERE/k) for k in own},parents={str(p.relative_to(DIP)):sha(p) for p in parents},
             plan_before_all_terminations=True,implementation="sealed while training diagnostics ran and before fitting or any separate bank outcome",
             threshold_grid=[-.08,-.03,0,.03,.08],ridge=4,initial_slack=3,stationary_slack=6)
    p=HERE/"pre-physical.json"
    if p.exists():assert read(p)==doc
    else:
        assert not any((HERE/k).exists() for k in ("training-rows.json","heads.json","autonomous-103"))
        write(p,doc)
    print("frozen",sha(p),flush=True)
if __name__=="__main__":main()
