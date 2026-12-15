"""Продолжение первой развилки с сохранением Adam на каждом замороженном бюджете."""
from pathlib import Path
import sys
from unittest.mock import patch

import torch

import elite_budget_checkpoint as trainer
import elite_initializer as legacy
import first_visit_student_v2 as study
from protocol import HERE, course, digest, read
from review_revision import revised


def register():
    source=Path(legacy.__file__).read_bytes()
    marker=b"if step%128==0:"
    assert source.count(marker)==1
    assert Path(trainer.__file__).read_bytes()==source.replace(marker,b"if step%128==0 or step==budget:")
    study.register()
    spec=dict(driver=digest(Path(__file__)),protocol=digest(study.OUT/"registration-v3.json"),previous=digest(Path(legacy.__file__)),
              trainer=digest(Path(trainer.__file__)),design="Persist the complete network, Adam, RNG, accumulated loss and physical optimizer-step counter at every frozen preparation budget, including step 32. The only change in the archived trainer is adding the end-of-budget condition. The three historical paired-policy preparation branches reached 32 without an Adam checkpoint and repeated those 32 updates to reach 128; account for 96 extra preparation updates, no additional native online commands.")
    return revised(study.OUT/"checkpoint-addendum.json",study.OUT/"checkpoint-addendum-v2.json",spec,"driver","protocol")


def check():
    spec=register()
    def setup():
        parameter=torch.nn.Parameter(torch.tensor([1.,-.7],dtype=torch.float64))
        return parameter,torch.optim.Adam([parameter],lr=.0001),torch.Generator().manual_seed(95002)
    def advance(model,lo,hi):
        p,adam,g=model
        for _ in range(lo,hi):
            x=torch.rand(2,generator=g,dtype=torch.float64)
            adam.zero_grad()
            ((p*x).sum()-.3).square().backward()
            adam.step()
    ref=setup()
    split=setup()
    advance(ref,0,128)
    advance(split,0,32)
    restored=setup()
    restored[0].data.copy_(split[0].detach())
    restored[1].load_state_dict(split[1].state_dict())
    restored[2].set_state(split[2].get_state())
    advance(restored,32,128)
    assert torch.equal(restored[0],ref[0]) and torch.equal(restored[2].get_state(),ref[2].get_state())
    a=ref[1].state[ref[0]]
    b=restored[1].state[restored[0]]
    assert all(torch.equal(a[k],b[k]) for k in a) and a["step"].item()==128
    course.register(study.OUT/"checkpoint-check-v2.json",dict(driver=spec["driver"],one_edit_verified=True,steps=[32,128],
                    matched_weights_rng_and_adam=True))
    print("Final-budget Adam and RNG checkpoint verified",flush=True)


def main():
    spec=register()
    assert read(study.OUT/"checkpoint-check-v2.json")["driver"]==spec["driver"]
    with patch.object(study,"original",trainer):
        study.main()


if __name__=="__main__":
    if sys.argv[1:]==["--check"]:
        check()
        study.check()
    elif sys.argv[1:]==["--check-budget"]: check()
    else: main()
