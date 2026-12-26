"""Apply the existing transfer procedure to separately registered public-route experiments."""
import argparse
import json
from compare_probe import trial
from prepare_wave3 import HERE,digest,encode,put
import transfer_selected as transfer


def main(family, stage):
    transfer.PLAN=HERE/"public-route-transfer.json"
    transfer.POLICIES=json.loads(transfer.PLAN.read_bytes())
    wave=transfer.POLICIES["families"][family]["wave"]
    regfile=HERE/f"wave{wave}-candidates.json"
    folder=HERE/f"transfer-banks-{wave}"
    receipt=folder/"public-route-provenance.json"
    if stage=="register":
        transfer.prepare(family)
        from audit_extra_blocks import verify
        prior=HERE/"extra-map-separation-service-options.json"
        names=list(json.loads(prior.read_bytes())["blocks"])
        for other in (82,84):
            if other!=wave and (HERE/f"transfer-banks-{other}/manifest.json").exists():
                names.extend(f"transfer-banks-{other}/block-{j}.jsonl" for j in range(1,5))
        names.extend(f"transfer-banks-{wave}/block-{j}.jsonl" for j in range(1,5))
        verify(f"transfer-{wave}",names)
        put(receipt,encode(dict(registration=digest(regfile),entry=digest(HERE/"public_route_transfer.py"),
                                separation=digest(HERE/f"extra-map-separation-transfer-{wave}.json"))))
        return
    reg=json.loads(regfile.read_bytes());proof=json.loads(receipt.read_bytes())
    assert proof["registration"]==digest(regfile) and proof["entry"]==digest(HERE/"public_route_transfer.py")
    assert proof["separation"]==digest(HERE/f"extra-map-separation-transfer-{wave}.json")
    assert reg["routine"]==digest(HERE/"transfer_selected.py") and reg["plan"]==digest(transfer.PLAN)
    assert reg["entry"]==digest(HERE/"selected_policy_entry.py") and reg["banks"]==digest(folder/"manifest.json")
    assert all(digest(HERE/n)==s for n,s in reg["source"].items())
    if stage=="decide":
        transfer.decide(wave,family)
    else:
        actor=transfer.Actors(reg)
        for block in stage.split(","):
            trial(block,actor,("first",family),folder.name,f"transfer-runs-{wave}",regfile.name)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("family",choices=("early-pocket","fuel-repair-bridge"))
    parser.add_argument("stage")
    args=parser.parse_args()
    main(args.family,args.stage)
