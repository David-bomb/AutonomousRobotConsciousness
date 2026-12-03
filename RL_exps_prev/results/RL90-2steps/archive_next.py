"""Keep the newer training programs, immutable weights, and actual paired trajectories in Diplom."""
from zipfile import ZipFile, ZIP_DEFLATED
import subprocess
from prepare_wave3 import HERE,ROOT,DIP,digest
from stage_wave4 import install


def main():
    assert subprocess.check_output(["git","-C",str(ROOT),"branch","--show-current"],text=True).strip()=="RL-2steps"
    survey=HERE/"survey";out=HERE/"paired-training.zip"
    members=sorted((survey/"paired-continuations").glob("*.npz"))+[survey/"paired-continuations/summary.json"]
    assert len(members)==181
    if not out.exists():
        with ZipFile(out.with_suffix(".partial"),"x",compression=ZIP_DEFLATED) as z:
            for p in members:z.write(p,p.relative_to(HERE))
        out.with_suffix(".partial").replace(out)
    with ZipFile(out) as z:
        assert len(z.namelist())==len(members) and all(z.read(p.relative_to(HERE).as_posix())==p.read_bytes() for p in members)
    common=["archive_next.py","fresh-development.json","generate_development.py","fresh_compare.py",
            "choose_wave5.py","compare_wave5.py","wave5-shortlist.json","data-and-selection.md","progress.md"]
    code=["paired_continuations.py","counterfactual_actor.py","paired-actor.pt","paired-actor.json",
          "opening_data.cpp","opening_data.dll","build_opening.cmd","fit_opening.py","opening_model.py","opening.pt",
          "opening-samples.json","opening-fit.json","grammar.cpp","grammar.dll","build_grammar.cmd","grammar_policy.py",
          "grammar.bin","grammar-fit.json","train_physical_switch.py","physical_switch.py","clone_wave4.py",
          "composed.py","search.py","grouped_search.py"]
    files=[out,*[HERE/n for n in common],*[survey/n for n in code],*(HERE/"development-new").glob("*")]
    for p in files:install(p,DIP/p.relative_to(HERE),digest(p))
    print("Verified",len(files),"files",out.name,digest(out))


if __name__=="__main__":main()
