"""Audit parameter provenance of the re-trained protected checkpoint."""
from train import ARCHIVE, HERE, CORRECTOR, digest, json_write, load_pt
import torch

def flatten(value, prefix=""):
    if isinstance(value,dict):
        for k,v in sorted(value.items()):
            yield from flatten(v,f"{prefix}.{k}" if prefix else k)
    elif torch.is_tensor(value):
        yield prefix,value

def groups(pack):
    return {"early":pack["early"],"late":pack["late"],"correction":pack["cautious_state"],
            "tree_direction":pack["sensor"],"tree_return":pack["residual"],"morph_return":pack["morph"]}

def main():
    trained_file=HERE/"model.pt"
    original=ARCHIVE/"protected-search/learned/model.pt"
    trained=groups(load_pt(trained_file))
    old=groups(load_pt(original))
    base=load_pt(CORRECTOR)
    summary={}
    for name,current in trained.items():
        old_values=dict(flatten(old[name]))
        new_values=dict(flatten(current))
        assert old_values.keys()==new_values.keys()
        for key,t in new_values.items():
            assert old_values[key].shape==t.shape
        changed=[k for k,t in new_values.items() if not torch.equal(t,old_values[k])]
        summary[name]=dict(tensors=len(new_values),different=len(changed),unchanged=[k for k in new_values if k not in changed])
    for group,base_name in (("early","early"),("late","late"),("correction","correction")):
        parent=dict(flatten(base[base_name]))
        assert all(torch.equal(t,parent[k]) for k,t in flatten(trained[group]))
    json_write(HERE/"provenance.json",{
        "archive_sha256":digest(original),"model_sha256":digest(trained_file),"shared_parent_sha256":digest(CORRECTOR),
        "change_by_group":summary,
        "source_chain":{f:digest(HERE/f) for f in ("registration.json","sensor.json","tree-freeze.json","morph-freeze.json")},
        "interpretation":"Equal coefficients can be independently reselected by the physical train-only return search. The preceding manifests record the executed fit and choice."})

if __name__=="__main__":
    main()
