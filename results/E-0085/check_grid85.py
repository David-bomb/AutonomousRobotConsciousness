from addressed85 import Sequence,features,overview_bins
from common85 import BlindView,env,np,output,save,torch
from routes85 import target_input


if __name__=="__main__":
    torch.set_num_threads(1)
    out=output("AP-GRID")
    seen=0
    for size in [*range(1,513),1023,2048,4097,10001,65535,100003]:
        coord=np.arange(size) if size<65535 else np.linspace(0,size-1,1024).round().astype(int)
        s=torch.zeros(len(coord),18)
        s[:,4:6]=float(np.log1p(size)/5)
        query=torch.zeros(len(coord),9)
        query[:,4]=torch.from_numpy(coord/max(1,size-1))
        query[:,5]=query[:,4].flip(0)
        xy=overview_bins(s,query).numpy()
        truth=np.column_stack([9*coord//size,9*coord[::-1]//size])
        assert np.array_equal(xy,truth),size
        seen+=xy.size
    state=env(dict(name="fixture",grid=["A.F...............RB","...................."],fuel=80,health=90))
    view=BlindView.observe(state.view)
    local,world,s,legal=features(view)
    q=target_input(view.position,(2,0),1,2,20)
    observed={}
    def capture(module,inputs):
        observed["marker"]=inputs[0][0,-1].detach().numpy().copy()
    model=Sequence()
    hook=model.overview[0].register_forward_pre_hook(capture)
    model(*[torch.as_tensor(a[None]) for a in (local,world,s,q)])
    hook.remove()
    assert np.argwhere(observed["marker"]==1).tolist()==[[0,0]]
    assert world[4,0,0]>0
    save(out/"result.json",dict(coordinates=seen,fixture=[0,0],old_coordinate=[0,1]))
