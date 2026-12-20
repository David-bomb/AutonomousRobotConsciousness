from early112 import *
import order112
def main():
    setup()
    folder=X/'checks/ordering'/digest(Path(order112.__file__))[:10]
    target=read(folder/'report.json')
    old,new=[side[0] for side in target['examples']]
    require(old['command']==new['command'] and not old['explore'] and not new['explore'],'expect greedy')
    start=sum(z['commands'][1][0] for z in target['waves'][:-1])
    live=read(folder/'diverging-wave.json')[1][0]
    dest=folder/digest(Path(__file__))[:10]
    data=lines(e(96)/'train.jsonl');rows=[r for r in data if r['tier']==1][:16]
    setup(95002);l=model('sarsa');deck=Deck(rows,[],95014,False)
    want=read(X/'early/A/S1/contract.json')
    require(want['initial']==fingerprint(capture(l)) and fingerprint(queue_of(deck))==want['initdeck'],'seed')
    plan=dict(device=profile(torch),base=want,cut=5,divergence=new,archive=digest(A/'seal.json'),code=digest(Path(__file__)))
    save(dest/'registration.json',plan)
    proof={};steps=[];ledger=[];recent={};original=l.actions
    def see(module,input_,output):
        if l.commands<new['command']<=l.commands+len(output):
            k=new['command']-l.commands-1
            q=output.detach()[k].cpu()
            require(k+1==new['lane'],'lane')
            recent['scores']=q.tolist();recent['top']=q.topk(2).indices.tolist()
            recent['gap']=float(q[int(new['action'])]-q[int(old['action'])])
            recent['inputs']=fingerprint(input_)
            recent['net']=net_digest(l.net)
            recent['adam']=fingerprint(l.optim.state_dict());recent['updates']=l.updates
            recent['view']=fingerprint([t[k] for t in input_])
    hook=l.net.register_forward_hook(see)
    def pick(states):
        actions,logs=original(states)
        if l.commands>=start:
            if l.commands<new['command']<=l.commands+len(actions):
                k=new['command']-l.commands-1;v=states[k]
                recent['position']=v[1].tolist() if hasattr(v[1],'tolist') else list(v[1])
                require(recent['top'][0]==actions[k]==int(new['action']),'argmax')
            ledger.extend(actions)
        return actions,logs
    l.actions=pick
    expect=lines(next((X/'early/A/S1').glob('gen-*/tape.bin')))
    end=0
    for i in range(5):
        require_strict(torch)
        rides=course.trainer.wave_train(l,deck,1024,'excess-v1')
        require(expect[end:end+len(rides)]==rides,'rollouts')
        end+=len(rides)
        steps.append(dict(commands=l.commands,updates=l.updates,loss=l.last_loss,drawn=end,tensors=net_digest(l.net),
            adam=fingerprint(l.optim.state_dict()),rng=fingerprint(l.rng.getstate())))
    require(ledger==[int(v['action']) for v in live],'all draws')
    hook.remove()
    require(bool(recent),'measurement')
    save(dest/'margin.json',dict(steps=steps,compare=recent,confirmed_chronology=len(ledger)))
    print('first divergence',recent,flush=True)
if __name__=='__main__':main()
