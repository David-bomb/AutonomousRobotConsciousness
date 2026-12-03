// Weighted paths of the measured length after a known first service.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
using namespace std;
namespace {
constexpr int inf=10000;
constexpr int dx[]={0,1,0,-1,1,1,-1,-1},dy[]={-1,0,1,0,-1,1,1,-1};
constexpr int opposite[]={2,3,0,1,6,7,4,5};
using Edges=vector<array<int,8>>;
vector<int> distances(const Edges& edge,int p,int q=-1){
    vector<int> d(edge.size(),inf),queue{p};d[p]=0;
    if(q>=0){queue.push_back(q);d[q]=0;}
    for(size_t i=0;i<queue.size();i++)for(int v:edge[queue[i]])
        if(v>=0 && d[v]==inf){d[v]=d[queue[i]]+1;queue.push_back(v);}
    return d;
}
}
extern "C" __declspec(dllexport) void path_sign(const char* board,int w,int h,int pos,int previous,
        const int* sites,int target,int depth,int old,double* out){
    fill(out,out+8*4,0.);
    if(depth<=0||depth>100)return;
    int n=w*h,s=1+target*2;Edges known(n),open(n),thin(n);
    auto inside=[&](int p){return p%w>0 && p%w<w-1 && p/w>0 && p/w<h-1;};
    auto plain=[&](int p){return inside(p) && board[p]!='#';};
    auto lattice=[&](int p){return plain(p)&&(board[p]!='?'||p%w%2||p/w%2);};
    for(int p=0;p<n;p++){
        known[p].fill(-1);open[p].fill(-1);thin[p].fill(-1);
        if(!plain(p))continue;
        for(int a=0;a<8;a++){
            int q=p+dx[a]+w*dy[a],i=p+dx[a],j=p+w*dy[a];
            if(!plain(q)||!plain(i)||!plain(j))continue;
            open[p][a]=q;
            if(lattice(p)&&lattice(q)&&lattice(i)&&lattice(j))thin[p][a]=q;
            if(board[p]!='?'&&board[q]!='?'&&board[i]!='?'&&board[j]!='?')known[p][a]=q;
        }
    }
    auto start=distances(known,pos),last=distances(known,previous),upper=distances(known,sites[s],sites[s+1]);
    vector<array<double,8>> next(n),cur(n);
    for(int mode=0;mode<4;mode++){
        const auto& eg=mode<=1?open:thin;
        auto lower=distances(eg,sites[s],sites[s+1]);
        for(auto &v:next)v.fill(0.);
        next[sites[s]].fill(1.);next[sites[s+1]].fill(1.);
        for(int time=depth-1;time>=1;time--){
            int rem=depth-time;
            for(int u=0;u<n;u++){
                cur[u].fill(0.);
                if(lower[u]>rem||start[u]<time||upper[u]<rem||(old>=0 && last[u]+rem<old))continue;
                double term[8]={};
                for(int a=0;a<8;a++){
                    int v=eg[u][a];if(v<0)continue;
                    const double unknown=mode%2==0?.36:.65;
                    const double diagonal=mode%2==0?.25:.55;
                    double weight=known[u][a]>=0?1.:unknown*(a>=4?diagonal:1.);
                    term[a]=weight*next[v][a];
                }
                for(int incoming=0;incoming<8;incoming++){
                    int prev=eg[u][opposite[incoming]];
                    if(prev<0)continue;
                    for(int a=0;a<8;a++){
                        int q=eg[u][a];
                        if(a==opposite[incoming]||term[a]<=0.)continue;
                        // An observed shortcut invalidates this two-edge part of a geodesic.
                        if(abs(q%w-prev%w)<=1 && abs(q/w-prev/w)<=1){
                            bool shortcut=false;
                            for(int z:known[prev])if(z==q){shortcut=true;break;}
                            if(shortcut)continue;
                        }
                        cur[u][incoming]+=term[a]*(a==incoming?1.3:1.);
                    }
                }
            }
            cur.swap(next);
        }
        double hi=0.;
        for(int a=0;a<8;a++){
            int v=known[pos][a];if(v<0)continue;
            out[4*a+mode]=next[v][a];hi=max(hi,next[v][a]);
        }
        if(hi>0)for(int a=0;a<8;a++)out[4*a+mode]/=hi;
    }
}
