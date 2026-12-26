// Simulate actual station encounters on a canonical shortest path, including a forced physical first step.
#include <cstdint>
#include <vector>
#include <algorithm>
#include <utility>
constexpr int dx[8]={0,1,0,-1,1,1,-1,-1},dy[8]={-1,0,1,0,-1,1,1,-1};
struct Map{
    int w,h,n,goal;
    const uint8_t* road;
    const uint8_t* kind;
    std::vector<std::vector<int>> fields;
    Map(int width,int height,const uint8_t* data,const uint8_t* types,const int* sites,int ns):
    w(width),h(height),n(w*h),goal(sites[0]),road(data),kind(types),fields(ns,std::vector<int>(n,-1)){
        std::vector<int> q(n);
        for(int i=0;i<ns;i++){
            int len=1;q[0]=sites[i];auto& ds=fields[i];ds[sites[i]]=0;
            for(int j=0;j<len;j++){
                int p=q[j];
                for(int a=0;a<8;a++){
                    int v=neighbor(p,a);if(v<0 || ds[v]>=0)continue;
                    ds[v]=ds[p]+1;q[len++]=v;
                }
            }
        }
    }
    int neighbor(int p,int a)const{
        int x=p%w,y=p/w,nx=x+dx[a],ny=y+dy[a];
        if(nx<0 || nx>=w || ny<0 || ny>=h)return -1;
        int v=ny*w+nx;
        return road[v] && road[y*w+nx] && road[ny*w+x] ? v:-1;
    }
    // Return a sequence of service symbols, stopping at B even when it is on the way to a different target.
    std::vector<int8_t> leg(int p,int t)const{
        const auto& d=fields[t];std::vector<int8_t> route;
        if(p<0 || d[p]<0){route.push_back(-1);return route;}
        while(d[p]>0){
            int next=-1;
            for(int a=0;a<8;a++){int v=neighbor(p,a);if(v>=0 && d[v]==d[p]-1){next=v;break;}}
            if(next<0){route.push_back(-1);return route;}
            p=next;route.push_back(p==goal?3:kind[p]);if(p==goal)break;
        }
        return route;
    }
};
extern "C" __declspec(dllexport) void optimistic(const uint8_t* roads,int w,int h,int pos,int* out){
    Map g(w,h,roads,roads,&pos,1);
    std::copy(g.fields[0].begin(),g.fields[0].end(),out);
}
struct Budget{
    int steps=0,fuel_used=0,h_used[2]={},fmin=1,hmin[2]={1,1};bool refueled=false,repaired=false,terminal=false;
    void step(int kind){
        steps++;fuel_used++;
        const int need=fuel_used+(kind!=1 && kind!=3);
        if(!refueled) fmin=std::max(fmin,need);else if(need>100)fmin=101;
        for(int parity=0;parity<2;parity++){
            h_used[parity]+=(steps+parity)%2==0;
            const int need_h=h_used[parity]+(kind!=2 && kind!=3);
            if(!repaired)hmin[parity]=std::max(hmin[parity],need_h);else if(need_h>100)hmin[parity]=101;
        }
        if(kind==1){refueled=true;fuel_used=0;}
        if(kind==2){repaired=true;h_used[0]=h_used[1]=0;}
        terminal=kind==3;
    }
};
extern "C" __declspec(dllexport) void requirements(const uint8_t* maps,const uint8_t* types,
    int w,int h,int nm,int start,const int* sites,int ns,const int* plans,int np,
    const int* selector,int nk,int16_t* out){
    std::vector<Map> graphs;
    for(int k=0;k<nm;k++)graphs.emplace_back(w,h,maps+k*w*h,types,sites,ns);
    // Index [map][source slot][destination site]. Slots before ns are sites, next eight are neighbors.
    using Legs=std::vector<std::vector<std::vector<int8_t>>>;
    std::vector<Legs> cache;
    for(const auto& g:graphs){
        Legs legs(ns+8,std::vector<std::vector<int8_t>>(ns));
        for(int slot=0;slot<ns+8;slot++){
            int from=slot<ns?sites[slot]:g.neighbor(start,slot-ns);
            for(int dest=0;dest<ns;dest++)legs[slot][dest]=g.leg(from,dest);
        }
        cache.push_back(std::move(legs));
    }
    for(int k=0;k<nk;k++)for(int i=0;i<np;i++)for(int a=0;a<8;a++){
        auto* v=out+((k*np+i)*8+a)*6;
        int slot=ns+a,fail=0,early=0;
        Budget b;
        const Map& g=graphs[selector[k*3]];
        int dest=g.neighbor(start,a);
        if(dest<0)fail=1;
        else{
            b.step(dest==sites[0]?3:types[dest]);
            if(b.terminal && plans[i*3]!=0)early=1;
        }
        for(int j=0;j<3 && !b.terminal && !fail;j++){
            int site=plans[i*3+j];
            if(site<0)break;
            const auto& path=cache[selector[k*3+j]][slot][site];
            for(int sym:path){
                if(sym<0){fail=j+1;break;}
                b.step(sym);
                if(b.terminal){early=site!=0;break;}
            }
            slot=site;
        }
        if(!b.terminal && !fail)fail=3;
        v[0]=fail?-1:std::min(b.steps,32760);
        v[1]=std::min(101,b.fmin);v[2]=std::min(101,b.hmin[0]);v[3]=std::min(101,b.hmin[1]);
        v[4]=fail;v[5]=early;
    }
}
