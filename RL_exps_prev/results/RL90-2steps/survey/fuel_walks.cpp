// Count non-reversing walks of the measured length on the public board.
// The unrestricted support contains every true shortest path to a nearest F.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace {
using namespace std;
constexpr int dx[]={0,1,0,-1,1,1,-1,-1},dy[]={-1,0,1,0,-1,1,1,-1};
constexpr int reverse_dir[]={2,3,0,1,6,7,4,5};
constexpr int inf=20000;
using Edges=vector<array<int,8>>;
using Layer=vector<array<double,8>>;

Edges edges(const char* grid,int w,int h,bool unknown,bool lattice){
    Edges out(w*h);
    auto road=[&](int x,int y){
        return x>0&&x<w-1&&y>0&&y<h-1&&grid[y*w+x]!='#'&&(unknown||grid[y*w+x]!='?')
               &&(!lattice||(x%2||y%2));
    };
    for(int p=0;p<w*h;++p){
        out[p].fill(-1);int x=p%w,y=p/w;
        if(!road(x,y))continue;
        for(int a=0;a<8;++a)if(road(x+dx[a],y+dy[a])&&road(x+dx[a],y)&&road(x,y+dy[a]))
            out[p][a]=p+dx[a]+w*dy[a];
    }
    return out;
}

vector<int> distance(const Edges& graph,vector<int> q){
    vector<int> d(graph.size(),inf);
    for(int p:q)d[p]=0;
    for(size_t i=0;i<q.size();++i)for(int n:graph[q[i]])if(n>=0&&d[n]==inf){
        d[n]=d[q[i]]+1;q.push_back(n);
    }
    return d;
}
}

extern "C" __declspec(dllexport) int fuel_walks(const char* grid,int w,int h,int pos,int prev,
                       int fuel,int repair,int old_fuel,int old_repair,double* out){
    using namespace std;
    fill(out,out+8*4,0.);
    if(w<3||h<3||fuel<=0||fuel>100)return 0;
    vector<int> f,r;
    bool has_square=false;
    for(int p=0;p<w*h;++p){
        if(grid[p]=='F')f.push_back(p);
        if(grid[p]=='R')r.push_back(p);
        if(!(p%w%2)&&!(p/w%2)&&grid[p]!='?'&&grid[p]!='#')has_square=true;
    }
    if(f.size()!=2||r.size()!=2)return -1;
    const auto known=edges(grid,w,h,false,false);
    const auto from=distance(known,{pos}),before=distance(known,{prev});
    const auto to_f=distance(known,f),to_r=distance(known,r);
    for(int mode=0;mode<4;++mode){
        bool lattice=mode>=2;
        if(lattice&&has_square)continue;
        const auto g=edges(grid,w,h,true,lattice);
        const auto lower_f=distance(g,f),lower_start=distance(g,{pos});
        Layer last(w*h),next(w*h);
        for(int p:f)last[p].fill(1.);
        for(int rem=1;rem<fuel;++rem){
            int t=fuel-rem;
            for(int p=0;p<w*h;++p){
                auto& value=next[p];value.fill(0.);
                if(lower_f[p]>rem||lower_start[p]>t||from[p]<t||to_f[p]<rem)continue;
                if(t+to_r[p]<repair)continue;
                if(old_fuel>=0&&abs(old_fuel-rem)>before[p])continue;
                // A route through the previous cell would also shorten its R gauge.
                if(old_repair>=0&&p==prev&&to_r[p]<old_repair)continue;
                array<double,8> terms{};int n=0;
                for(int a=0;a<8;++a){
                    int q=g[p][a];if(q<0)continue;
                    double weight=1.;
                    if(mode&&grid[q]=='?')weight=lattice&&((q%w)%2&&(q/w)%2)?1.:.60;
                    if(mode==1&&a>=4)weight*=.64;
                    terms[a]=weight*last[q][a];++n;
                }
                array<double,9> prefix{},suffix{};
                for(int a=0;a<8;++a)prefix[a+1]=prefix[a]+terms[a];
                for(int a=7;a>=0;--a)suffix[a]=suffix[a+1]+terms[a];
                for(int incoming=0;incoming<8;++incoming){
                    int rev=reverse_dir[incoming];
                    double v=prefix[rev]+suffix[rev+1];
                    if(mode==3)v+=.70*terms[incoming];
                    // Distribute weight across possible forward continuations for the two normalized modes.
                    if(mode==1||mode==3)v/=max(1,n-1);
                    value[incoming]=max(0.,v);
                }
            }
            next.swap(last);
        }
        for(int a=0;a<8;++a){
            int q=known[pos][a];
            if(q>=0&&g[pos][a]==q)out[4*a+mode]=last[q][a];
        }
        double mass=0.;for(int a=0;a<8;++a)mass+=out[4*a+mode];
        if(mass)for(int a=0;a<8;++a)out[4*a+mode]/=mass;
    }
    return 1;
}
