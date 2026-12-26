"""Synthetic, CPU-only test of packed unequal address sets and noncontiguous minibatches."""
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BRANCH = HERE.parent
sys.path.insert(0,str(BRANCH))
from ppo import pack, minibatch
from policy_impl import BlindView, Encoder, load_net, single, tensors, torch, np


def main():
    torch.set_num_threads(1)
    weights = BRANCH/"runs/P03/u-0064/actor.pt"
    expected = "dde0b73ae1d7e99c4572d66619fe9706fd47ee7d623ae175ccdd14d7563ee152"
    assert sha256(weights.read_bytes()).hexdigest() == expected == json.loads((weights.parent/"metrics.json").read_bytes())["actor_sha256"]
    examples = [
        (("#####","#...#","#...#","#####"),(2,1),None,None),
        (("#######","#F...F#","#.....#","#.....#","#######"),(3,2),3,None),
        (("########","#F..R..#","#....F.#","#..R...#","########"),(3,2),2,1)]
    enc = Encoder()
    data = []
    for memory, (x,y), fuel, repair in examples:
        window=tuple(row[x-1:x+2] for row in memory[y-1:y+2])
        view=BlindView(memory,window,(x,y),1,0,fuel,repair,None,None)
        data.append(enc.encode(view))
    model=load_net(weights)
    # Repeat different numbers of views from each map and interleave their disjoint address ranges.
    groups=[[0,0],[1],[2,2,2]]
    blocks=[[np.stack([data[i][j] for i in g]) for j in range(6)] for g in groups]
    packed=tensors(pack(blocks))
    ordering=[i for g in groups for i in g]
    selector=[5,0,2,5,3,1,4,0]
    with torch.inference_mode():
        actual=model(*minibatch(packed,torch.tensor(selector)))[0]
        solo=torch.cat([model(*single(data[ordering[k]]))[0] for k in selector])
        prob=(actual/.85).softmax(-1)
        diff=float((prob-(solo/.85).softmax(-1)).abs().max())
        illegal=float(prob.masked_select(~packed[4][selector]).sum())
    counts=[len(entry[3]) for entry in data]
    assert len(set(counts))==3 and actual.shape==(8,8)
    assert diff<5e-5 and illegal==0 and torch.equal(actual.argmax(-1),solo.argmax(-1))
    with (HERE/"batch-repeat.json").open("x",encoding="utf-8",newline="\n") as f:
        report=dict(weights_sha256=expected,address_counts=counts,packed_views=len(ordering),selector=selector,
                    compared_logits=int(actual.numel()),max_probability_difference=diff,illegal_probability_sum=illegal,
                    matching_argmax=8,synthetic_only=True)
        json.dump(report,f,indent=2)
        f.write("\n")
    print(report)


if __name__=="__main__":
    main()
