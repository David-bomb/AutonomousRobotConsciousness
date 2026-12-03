// Two native moves followed by a fixed station-itinerary value in one hypothetical world.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>
#include <limits>
using namespace std;
namespace {
constexpr int DX[]={0,1,0,-1,1,1,-1,-1}, DY[]={-1,0,1,0,-1,1,1,-1}, INF=1000000;
struct State { int p,f,h,par,term=0; };
struct World {
    int w,h,n,goal;
    const uint8_t *road,*kind;
    vector<int> sites,types;
    vector<array<int,8>> edge;
    vector<vector<int>> dist;
    World(int width,int height,int b,const uint8_t* grid,const uint8_t* kinds):
        w(width),h(height),n(w*h),goal(b),road(grid),kind(kinds),edge(n) {
        sites.push_back(goal);types.push_back(0);
        for(int p=0;p<n;p++) {
            if(kind[p]){sites.push_back(p);types.push_back(kind[p]);}
            for(int a=0;a<8;a++){
                int x=p%w,y=p/w,nx=x+DX[a],ny=y+DY[a];
                edge[p][a]=-1;
                if(nx>=0&&nx<w&&ny>=0&&ny<h&&road[p]&&road[ny*w+nx]&&road[y*w+nx]&&road[ny*w+x]) edge[p][a]=ny*w+nx;
            }
        }
        vector<int> queue(n);
        for(int t:sites){
            vector<int> field(n,INF);int lo=0,hi=0;field[t]=0;queue[hi++]=t;
            while(lo<hi){int p=queue[lo++];for(int q:edge[p]) if(q>=0&&field[q]==INF){field[q]=field[p]+1;queue[hi++]=q;}}
            dist.push_back(std::move(field));
        }
    }
    State step(State s,int a)const {
        if(s.term)return s;
        const int to=edge[s.p][a];s.f--;s.h-=s.par;s.par=1-s.par;
        if(to>=0){s.p=to;if(kind[to]==1)s.f=100;if(kind[to]==2)s.h=100;}
        s.term=s.p==goal?1:(s.f<=0||s.h<=0?2:0);return s;
    }
    void obs(int p,int* result)const{
        int bits=0;int x=p%w,y=p/w;
        for(int dy=-1;dy<=1;dy++)for(int dx=-1;dx<=1;dx++){
            int xx=x+dx,yy=y+dy;
            if(xx>=0&&xx<w&&yy>=0&&yy<h&&road[yy*w+xx])bits|=1<<((dy+1)*3+dx+1);
        }
        int near[]={INF,INF,INF};
        for(int j=1;j<(int)sites.size();j++)near[types[j]]=min(near[types[j]],dist[j][p]);
        result[0]=bits;result[1]=near[1]==INF?-1:near[1];result[2]=near[2]==INF?-1:near[2];
    }
    // 'f' and 'life' count commands remaining before each resource would terminate the episode.
    float route(int p,int f,int life,int par,int first,int second)const{
        int length=0,shortfall=0;
        for(int site:{first,second,0}){
            if(site<0)continue;
            int k=types[site],d=dist[site][p]; if(d>=INF)return -1000;
            // A zero length leg does not constitute a visit or refill.
            if(d==0 && site!=0)continue;
            bool fuel_terminal=(k==0||k==1), health_terminal=(k==0||k==2);
            shortfall=max(shortfall,max(d+(fuel_terminal?0:1)-f,d+(health_terminal?0:1)-life));
            length+=d;f-=d;life-=d;par=(par+d)%2;
            if(k==1)f=100;
            if(k==2)life=200-par;
            p=sites[site];
        }
        return -min(100,length)/20.0f-.2f*min(40,shortfall);
    }
    float value(State s)const{
        if(s.term)return s.term==1?2.f:-20.f;
        int life=2*s.h-s.par;
        float best=route(s.p,s.f,life,s.par,-1,-1);
        for(int i=1;i<(int)sites.size();i++){
            best=max(best,route(s.p,s.f,life,s.par,i,-1));
            for(int j=1;j<(int)sites.size();j++)if(types[j]!=types[i])best=max(best,route(s.p,s.f,life,s.par,i,j));
        }
        if(best<=-999)return -10.f-.02f*max(abs(s.p%w-goal%w),abs(s.p/w-goal/w));
        return best;
    }
};
}
extern "C" __declspec(dllexport) void tree62(const uint8_t* roads,const uint8_t* kind,
    int nw,int w,int h,int pos,int goal,const int* reserves,int nr,
    float* second,float* first,int* observations,int* terminal,int* destinations) {
    for(int k=0;k<nw;k++){
        World g(w,h,goal,roads+k*w*h,kind);
        for(int a=0;a<8;a++){
            int dest=g.edge[pos][a];destinations[k*8+a]=dest;
            g.obs(dest<0?pos:dest,observations+(k*8+a)*3);
            for(int t=0;t<nr;t++){
                int ix=(k*nr+t)*8+a;
                State root={pos,reserves[3*t],reserves[3*t+1],reserves[3*t+2]};
                State x=g.step(root,a);
                terminal[ix]=x.term;
                first[ix]=g.value(x)-(dest<0?.25f:0.f);
                for(int b=0;b<8;b++){
                    auto y=g.step(x,b);
                    float cost=(dest<0?.25f:0.f)+(!x.term&&g.edge[x.p][b]<0?.25f:0.f);
                    second[ix*8+b]=g.value(y)-cost;
                }
            }
        }
    }
}
