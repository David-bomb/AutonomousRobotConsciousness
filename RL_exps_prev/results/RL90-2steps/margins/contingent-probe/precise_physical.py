from collections import defaultdict
import physical
from precise_controller import HERE, MODES, action_groups, np, second_values, scores_with

original_note = physical.note


def detailed(data,step,view,previous,stats,examples):
    sample,old,grouped,strict = data
    original_note((sample,old,np.broadcast_to(grouped,(3,8,7))),step,view,previous,stats,examples)
    rows=action_groups()
    by_reading=defaultdict(dict)
    sums=np.zeros((2,8))
    for (a,mode,df,dr,mask),q in rows:
        best=int(q.argmax())
        sums[mode,a]+=q[best]
        by_reading[int(a),int(df),int(dr)][int(mask)]=(best,q)
    assert np.allclose(sums.T,grouped[:,:2],rtol=1e-11,atol=1e-11)
    assert np.allclose(strict[:,:,3],sums,rtol=1e-11,atol=1e-11)
    for (a,df,dr), windows in by_reading.items():
        weak=windows[-1][1]
        full=[(k,b,q) for k,(b,q) in windows.items() if k>=0]
        assert np.allclose(sum(q for _,_,q in full),weak,rtol=1e-11,atol=1e-11)
        diff=sum(q[b] for k,b,q in full)-weak.max()
        if diff>1e-8:
            stats["readings_with_window_action_gain"]+=1
            if diff>examples.get("different_second",{}).get("gain",0):
                examples["different_second"]=dict(gain=float(diff),step=step,position=view.position,
                    first=a,distances=[df,dr],weak_action=int(weak.argmax()),weak_scores=weak.tolist(),
                    windows=[dict(mask=k,action=b,scores=q.tolist()) for k,b,q in sorted(full)])
    stats["group_values_recomputed"]+=len(rows)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--replicate",action="store_true")
    args=parser.parse_args()
    physical.FOLDER=HERE/("physical-replication" if args.replicate else "physical-mixed")
    physical.MODES=MODES
    physical.second_values=second_values
    physical.scores_with=scores_with
    physical.note=detailed
    physical.main(68 if args.replicate else 56,48)
