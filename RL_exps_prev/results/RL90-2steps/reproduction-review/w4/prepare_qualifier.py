"""Restore four immutable qualification inputs (only source, parent inventories and the preregistered rule)."""
from hashlib import sha256
from pathlib import Path
import json
HERE=Path(__file__).resolve().parent
DIP=Path("C:/Users/David/University/Diplom/results/RL90-2steps")
items={"prepare_wave3.py":"965e7e8d5cf1c292d9006e228fb7091d02945eefdb904c8889e722c5812d3efb",
       "wave1/seal.json":"741dd3ac0e470a842161d3acf89e8bf479bee494417aa8b5e677a8cbaab7e411",
       "wave1-runtime.json":"e1c3b2ef0849d99642abf5046c4efdfcf80d1e583bdec7c51eacfe72a4fbeaa8",
       "wave4-plan.json":"66a916ba026ab3364fc3f60beb934c09f3ebf510c55e59835c70bb480ea8438f"}
if __name__=="__main__":
    for n,h in items.items():
        dst=HERE/"clean/results/RL90-2steps"/n if n!="wave4-plan.json" else HERE/"reference-plan.json"
        b=(DIP/n).read_bytes()
        if sha256(b).hexdigest()!=h or dst.exists() and dst.read_bytes()!=b:raise ValueError(n)
        if not dst.exists():
            dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(b)
    print("Four qualification inputs verified.")

