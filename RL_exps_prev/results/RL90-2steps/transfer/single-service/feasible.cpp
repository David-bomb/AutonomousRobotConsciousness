// Upper support for the true nearest-service distance after each legal action.
#include <algorithm>
#include <array>
#include <vector>
using namespace std;
namespace {
constexpr int inf=30000, dx[]={0,1,0,-1,1,1,-1,-1},dy[]={-1,0,1,0,-1,1,1,-1},opp[]={2,3,0,1,6,7,4,5};
using Edges=vector<array<int,8>>;
vector<int> bfs(const Edges& e,int p,int q=-1){
    vector<int>d(e.size(),inf),items{p};d[p]=0;if(q>=0){items.push_back(q);d[q]=0;}
    for(size_t i=0;i<items.size();++i)for(int v:e[items[i]])if(v>=0&&d[v]==inf){d[v]=d[items[i]]+1;items.push_back(v);}
    return d;
}
}
extern "C" __declspec(dllexport) void viable_paths(const char* m,int w,int h,int pos,int prev,const int* sites,
        int target,int distance,int old,int stock,int* out){
    const int n=w*h,s=1+2*target;
    Edges open(n),known(n),arrival(n);
    for(int p=0;p<n;p++){
        open[p].fill(-1);known[p].fill(-1);
        if(m[p]=='#')continue;
        int x=p%w,y=p/w;
        for(int a=0;a<8;a++){
            int X=x+dx[a],Y=y+dy[a];
            if(X<0||X>=w||Y<0||Y>=h)continue;
            int v=Y*w+X,i=y*w+X,j=Y*w+x;
            if(m[v]=='#'||m[i]=='#'||m[j]=='#')continue;
            open[p][a]=v;
            if(m[p]!='?'&&m[v]!='?'&&m[i]!='?'&&m[j]!='?')known[p][a]=v;
        }
    }
    for(int u=0;u<n;u++)for(int a=0;a<8;a++){
        int v=open[u][a],bits=0;
        if(v>=0)for(int in=0;in<8;in++){
            int before=open[u][opp[in]];
            if(before<0||before==v)continue;
            if(find(known[before].begin(),known[before].end(),v)!=known[before].end())continue;
            bits|=1<<in;
        }
        arrival[u][a]=bits;
    }
    const auto start=bfs(known,pos),before=bfs(known,prev),upper=bfs(known,sites[s],sites[s+1]);
    const auto lower=bfs(open,sites[s],sites[s+1]),goal=bfs(open,sites[0]);
    fill(out,out+8*5,0);
    for(int a=0;a<8;a++){
        int q=known[pos][a];if(q<0)continue;
        int* row=out+5*a;row[0]=1;row[4]=1+goal[q];
        const auto from=bfs(known,q);
        for(int len=max(0,distance-1);len<=min(stock-1,distance+1);len++){
            int col=2+len-distance;
            if(lower[q]>len||upper[q]<len||(q==prev&&old>=0&&old!=len))continue;
            if(len==0){row[col]=q==sites[s]||q==sites[s+1];continue;}
            vector<unsigned char> next(n,0),cur(n,0);
            next[sites[s]]=255;next[sites[s+1]]=255;
            for(int t=len-1;t>=1;t--){
                fill(cur.begin(),cur.end(),0);int remain=len-t;
                for(int u=0;u<n;u++){
                    if(lower[u]>remain||upper[u]<remain||from[u]<t||start[u]+remain<distance||distance+start[u]<remain)continue;
                    if(old>=0&&(before[u]+remain<old||before[u]+old<remain))continue;
                    int bits=0;
                    for(int j=0;j<8;j++){
                        int v=open[u][j];
                        if(v>=0&&(next[v]&(1<<j)))bits|=arrival[u][j];
                    }
                    cur[u]=static_cast<unsigned char>(bits);
                }
                next.swap(cur);
            }
            for(int j=0;j<8;j++){
                int v=open[q][j];
                if(v>=0 && (next[v]&(1<<j))){row[col]=1;break;}
            }
        }
    }
}
