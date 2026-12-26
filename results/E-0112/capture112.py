from stream112 import *
def try_graph(case):
    setup()
    device='cuda'
    x=torch.rand(48,32,64,64,device=device,requires_grad=True) if case=='cell' else torch.rand(48,8,device=device,requires_grad=True)
    mask=torch.arange(48,device=device)%8
    if case=='cell':fn=lambda:x[torch.arange(48,device=device),:,mask,mask]
    elif case=='action':fn=lambda:x.gather(1,mask[:,None])
    else:fn=lambda:x.log_softmax(1)
    def step():
        return torch.autograd.grad(fn().sum(),x)
    s=torch.cuda.Stream();s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):check=step()
    torch.cuda.current_stream().wait_stream(s)
    g=torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g,stream=s):
            result=step()
        g.replay()
        expect=torch.equal(check[0],result[0]);note='exact' if expect else 'mismatch'
    except Exception as e1:
        err=e1.__context__ or e1
        note=str(err).splitlines()[0]
    print(case,note,flush=True)
    save(X/'checks/speed/ops'/(case+'.json'),dict(case=case,graph=note))
if __name__=='__main__':try_graph(sys.argv[1])
