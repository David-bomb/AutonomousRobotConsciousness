// Necessary service-route bounds from observed cells and two physical sensor readings.
#include <algorithm>
#include <array>
#include <vector>
using namespace std;
namespace {
constexpr int inf=10000;
constexpr int dx[]={0,1,0,-1,1,1,-1,-1},dy[]={-1,0,1,0,-1,1,1,-1};
using Graph=vector<array<int,8>>;
vector<int> distances(const Graph& g,int src){
    vector<int> dist(g.size(),inf),queue(g.size());
    int end=1;dist[src]=0;queue[0]=src;
    for(int i=0;i<end;i++)for(int v:g[queue[i]])if(v>=0 && dist[v]==inf){
        dist[v]=dist[queue[i]]+1;queue[end++]=v;
    }
    return dist;
}
}
extern "C" __declspec(dllexport) void lower_bounds(const char* grid,int w,int h,int pos,int old,
        const int* sites,const int* readings,int* action,int* inter){
    int n=w*h;
    Graph known(n),open(n);
    for(int u=0;u<n;u++){
        known[u].fill(-1);open[u].fill(-1);
        if(grid[u]=='#')continue;
        int x=u%w,y=u/w;
        for(int a=0;a<8;a++){
            int X=x+dx[a],Y=y+dy[a];
            if(X<0||Y<0||X>=w||Y>=h)continue;
            int v=Y*w+X,i=y*w+X,j=Y*w+x;
            if(grid[v]=='#'||grid[i]=='#'||grid[j]=='#')continue;
            open[u][a]=v;
            if(grid[u]!='?'&&grid[v]!='?'&&grid[i]!='?'&&grid[j]!='?')known[u][a]=v;
        }
    }
    array<vector<int>,5> kd,od;
    for(int j=0;j<5;j++){
        kd[j]=distances(known,sites[j]);od[j]=distances(open,sites[j]);
    }
    array<vector<int>,2> seen={distances(known,pos),distances(known,old)};
    array<array<int,2>,5> to_service{};
    for(int j=0;j<5;j++)for(int t=0;t<2;t++)
        to_service[j][t]=min(kd[2*t+1][sites[j]],kd[2*t+2][sites[j]]);
    auto floor_from=[&](array<int,2> to_observer,int j,int optimistic){
        // Every path to j can be extended by a definitely known path to service t.
        int lb=optimistic;
        for(int k=0;k<2;k++)for(int t=0;t<2;t++)
            lb=max(lb,readings[k*2+t]-to_observer[k]-to_service[j][t]);
        return lb;
    };
    for(int i=0;i<5;i++)for(int j=0;j<5;j++){
        int d=od[i][sites[j]];
        for(int k=0;k<2;k++)for(int t=0;t<2;t++){
            d=max(d,readings[2*k+t]-seen[k][sites[i]]-to_service[j][t]);
            d=max(d,readings[2*k+t]-seen[k][sites[j]]-to_service[i][t]);
        }
        inter[5*i+j]=d;
    }
    fill(action,action+40,inf);
    for(int a=0;a<8;a++){
        int q=known[pos][a];if(q<0)continue;
        auto prefix=distances(known,q);
        array<int,5> lo;
        for(int j=0;j<5;j++)lo[j]=kd[j][q];
        for(int u=0;u<n;u++){
            if(prefix[u]>=200)continue;
            for(int b:open[u]){
                if(b<0||prefix[b]<=prefix[u])continue;
                // If the entire edge is definitely known, it cannot be the first hidden edge.
                if(find(known[u].begin(),known[u].end(),b)!=known[u].end())continue;
                array<int,2> to_observer;
                for(int k=0;k<2;k++)to_observer[k]=min(seen[k][b],seen[k][u]+1);
                array<int,5> reach;
                for(int j=0;j<5;j++)reach[j]=min(kd[j][b],kd[j][u]+1);
                bool compatible=true;
                for(int k=0;k<2;k++)for(int t=0;t<2;t++)
                    if(to_observer[k]+min(reach[2*t+1],reach[2*t+2])<readings[2*k+t])compatible=false;
                if(!compatible)continue;
                for(int j=0;j<5;j++){
                    int remainder=floor_from(to_observer,j,od[j][b]);
                    if(remainder<=reach[j])lo[j]=min(lo[j],prefix[u]+1+remainder);
                }
            }
        }
        for(int j=0;j<5;j++)action[5*a+j]=min(201,1+floor_from({seen[0][q],seen[1][q]},j,lo[j]));
    }
}
