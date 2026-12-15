"""RV01Y. Inspect two registered T01 tails using the actual initial critic."""
from engine import RUNS,base,c,np,pp,roll,save,torch,wave


def main():
    out=RUNS/"RV01Y"
    out.mkdir(exist_ok=False)
    rows=[r for arm in "AR" for r in c.lines(RUNS/f"RV01{arm}/u-0001/episodes.jsonl")]
    data=c.bank("train")
    actor=base.load_policy(RUNS/"RV00/initial.pt")
    torch.manual_seed(5504)
    critic=pp.Critic().eval()
    result=[]
    for r in [min(rows,key=lambda y:y["steps"]),max(rows,key=lambda y:y["steps"])]:
        env=c.env_for(data[r["name"]])
        for a in r["prefix"]:
            env.step(base.MOVES[int(a)])
        d={p:n for p,n,_ in wave(env.level.grid,[env.level.goal])}
        priv=[]
        forced=0
        err_p=0.
        with torch.inference_mode():
            for a in r["moves"]:
                v=base.BlindView.observe(env.view)
                features=actor.encoder.encode(v)
                lp=(actor.net(*base.single(features))[0][0]/c.TEMP).log_softmax(-1)
                err_p=max(err_p,abs(float(lp[int(a)])-r["old_lp"][len(priv)]))
                if int(features[4].sum())==1:
                    assert float(lp[int(a)].exp())==1.
                    forced+=1
                priv.append(roll.privileged(env,d[env.position])[0])
                env.step(base.MOVES[int(a)])
            values=critic(torch.from_numpy(np.stack(priv))).squeeze(-1).numpy()
        reward=np.asarray(r["shaped"],np.float32)
        delta=reward+c.GAMMA*np.r_[values[1:],0.]-values
        direct=np.array([np.dot((c.GAMMA*c.LAMBDA)**np.arange(len(delta)-i),delta[i:]) for i in range(len(delta))])
        adv,target=pp.gae(reward,values)
        err=max(float(np.abs(adv-direct).max()),float(np.abs(target-(direct+values)).max()))
        assert err<2e-5 and err_p<1e-5
        result.append(dict(name=r["name"],prefix=len(r["prefix"]),tail=len(priv),advantage_max_error=err,
                           checked_single_actions=forced,old_logp_max_error=err_p,first_target=float(target[0])))
    save(out/"summary.json",dict(cases=result))


if __name__=="__main__":
    main()
