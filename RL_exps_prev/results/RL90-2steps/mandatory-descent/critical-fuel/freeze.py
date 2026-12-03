import ast
from common import HERE,LAB,DIP,RUN,SURVEY,read,write,sha
def main():
    paths="common.py domain.py features.py arrays.py learner.py samples.py control.py returns.py autonomous.py station.py banks.py plan.md registration.json banks.json freeze.py".split()
    parent=[*(SURVEY/k for k in ("necessary_order.py","service_order_bound.py","first_refuel.py","fuel_walk_policy.py","fuel_walks.dll","walk_grammar.py","walk_grammar.dll","walk-grammar-rank.npz","walk-turns.bin","layout_weights.py","layout_density.dll","growth_sampling.py","paths.bin")),
            RUN/"wave9/seal.json",RUN/"origin/arrival-arbitration/sources.py",DIP/"maze/environment.py"]
    original=LAB/"projects/diplom-rl90/individual_order_screen.py";txt=original.read_text(encoding="utf8")
    exact=ast.get_source_segment(txt,next(n for n in ast.parse(txt).body if isinstance(n,ast.FunctionDef) and n.name=="station_mask"))+"\n"
    assert (HERE/"station.py").read_text(encoding="utf8")==exact
    doc=dict(own={n:sha(HERE/n) for n in paths},parents={p.relative_to(DIP).as_posix():sha(p) for p in parent},named_function_source=sha(original),
        registration=sha(HERE/"registration.json"),stage="plan registered before any observations; implementation sealed during initial collection, before any learned weights or held outcomes")
    p=HERE/"freeze.json"
    if p.is_file():assert read(p)==doc
    else:
        assert not any((HERE/n).exists() for n in ("preliminary.json","heads.json","terminal-fit.json","trips-103"));write(p,doc)
    print("frozen sources",sha(p),flush=True)
if __name__=="__main__":main()
