"""D02: заранее определённые изоляционные сравнения, вне отбора снимка."""
from collections import Counter
import time
import torch
from ports import Actor, OFF, entry, legal, static_features, resolve
from series import DEV, HERE, append, episode, evaluate, load_net, read_rows, save, sha


class Diagnostic:
    def __init__(self, base, mode):
        self.base = base
        self.mode = mode

    @torch.inference_mode()
    def decision(self, v, audit=False):
        a = self.base.decision(v)[0]
        ports = legal(v)
        incoming = entry(v)
        new = a
        if self.mode == "Cgoal" and (v.dx,v.dy) in OFF:
            direct = OFF.index((v.dx,v.dy))
            if direct in ports:
                new = direct
        if self.mode == "H-no-turn" and v.window[1][1] in "FR" and len(ports)>1 and a == incoming:
            q = self.base.net(torch.from_numpy(static_features(v))).numpy()
            new = resolve(q, ports, tuple(j for j in ports if j != incoming), incoming, "cycle")
        return new,a,0,(new!=a),new


def main():
    save(HERE/"D02-started.json",dict(source=sha(HERE/"diagnostics.py"),utc=time.time()))
    start = time.perf_counter()
    bank = read_rows(DEV)
    for mode, base_mode in (("Cgoal","C"), ("H-no-turn","H")):
        tag = "D02-"+mode
        net = load_net("R01-cycle-u08.pt")
        rows = []
        for case in bank:
            row = episode(case, Diagnostic(Actor(net,base_mode,"cycle"), mode))
            rows.append(row)
            append(HERE/(tag+".jsonl"), row)
        save(HERE/(tag+"-score.json"),dict(success=sum(r["success"] for r in rows),
             changes=sum(r["changed_driver"] for r in rows),status=dict(Counter(r["status"] for r in rows))))
    for tag,mode,weights in (("D02-pre-independent-P","P","T01-prepared.pt"),
                             ("D02-pre-independent-H","H","T01-prepared.pt"),
                             ("D02-after-independent-P","P","R01-independent-u08.pt")):
        evaluate(tag,mode,"independent",weights,bank)
    save(HERE/"D02-complete.json",dict(seconds=time.perf_counter()-start))


if __name__ == "__main__":
    main()

