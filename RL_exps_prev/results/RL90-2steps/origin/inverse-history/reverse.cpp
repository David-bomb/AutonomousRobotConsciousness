#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <queue>
#include <unordered_set>
#include <vector>
using namespace std;
namespace {
constexpr int INF=999;
using V=vector<int>;
struct Graph {
    int w,h,n;
    vector<array<int,8>> edges;
    Graph(const char* g,int width,int height,bool optimistic):w(width),h(height),n(w*h),edges(n){
        for(auto &e:edges)e.fill(-1);
        int offsets[]={-w,1,w,-1,1-w,1+w,w-1,-1-w};
        auto road=[&](int p){return g[p]!='#'&&(optimistic||g[p]!='?')&&p/w>0&&p/w<h-1&&p%w>0&&p%w<w-1;};
        for(int p=w+1;p<n-w-1;p++)if(road(p)){
            for(int a=0;a<4;a++)if(road(p+offsets[a]))edges[p][a]=p+offsets[a];
            for(int a=0;a<4;a++)if(edges[p][a]>=0&&edges[p][(a+1)%4]>=0&&road(p+offsets[a+4]))edges[p][a+4]=p+offsets[a+4];
        }
    }
    V distances(int p,V* pred=nullptr)const {
        V d(n,INF),q{p};d[p]=0;if(pred)pred->assign(n,-1);
        for(size_t i=0;i<q.size();i++)for(int v:edges[q[i]])if(v>=0&&d[v]==INF){
            d[v]=d[q[i]]+1;q.push_back(v);if(pred)(*pred)[v]=q[i];
        }
        return d;
    }
};
}
// All arrays are caller-owned. Output candidate columns: cell, d(old), d(now),
// proved lower duration, witnessed duration, predecessor estimate flag, exact flag,
// open and observed distances to the five landmarks, origin-direction per action.
extern "C" __declspec(dllexport) int infer(const char* g,int w,int h,int p,int old,const int* sites,
                                           int effort,int* cands,int* local,int* info){
    const int n=w*h;Graph known(g,w,h,false),open(g,w,h,true);
    V pred,dist=known.distances(p,&pred),seen(n);
    auto window=[&](int u){V cells;for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++)cells.push_back(u+j*w+i);return cells;};
    for(int i=0;i<n;i++)seen[i]=g[i]!='?'&&g[i]!='F'&&g[i]!='R';
    int shown=count(seen.begin(),seen.end(),1),oldguess=p,hitsbest=0;
    vector<int> all;V id(n,-1);
    for(int u=0;u<n;u++)if(dist[u]<INF){
        V wd=window(u);
        if(any_of(wd.begin(),wd.end(),[&](int k){return k<0||k>=n||g[k]=='?';}))continue;
        if(dist[u]<=48){
            V covered(n);for(int i=u;i!=-1;i=pred[i])for(int k:window(i))covered[k]=seen[k];
            int hits=count(covered.begin(),covered.end(),1);
            if(hits>hitsbest){oldguess=u;hitsbest=hits;}
        }
        if(g[u]=='.'){id[u]=(int)all.size();all.push_back(u);}
    }
    int m=(int)all.size();if(old<0)old=p;
    if(id[old]<0||id[p]<0)return 0;
    vector<V> adj(m),cover(n);
    for(int i=0;i<m;i++){
        for(int k:known.edges[all[i]])if(k>=0&&id[k]>=0)adj[i].push_back(id[k]);
        for(int k:window(all[i]))if(seen[k])cover[k].push_back(i);
    }
    vector<V> matrix(m,V(m,INF));
    for(int s=0;s<m;s++){V q{s};matrix[s][s]=0;for(size_t i=0;i<q.size();i++)for(int k:adj[q[i]])if(matrix[s][k]==INF){
        matrix[s][k]=matrix[s][q[i]]+1;q.push_back(k);}}
    int cur=id[p],prev=id[old];vector<V> clauses;
    // All shown ordinary cells need a visiting window. Keep only minimal clauses.
    for(int k=0;k<n;k++)if(seen[k]){
        V a;for(int j:cover[k])if(matrix[prev][j]<INF)a.push_back(j);
        if(a.empty())return 0;
        if(find(a.begin(),a.end(),cur)!=a.end()||find(a.begin(),a.end(),prev)!=a.end())continue;
        if(any_of(clauses.begin(),clauses.end(),[&](const V& b){return includes(a.begin(),a.end(),b.begin(),b.end());}))continue;
        clauses.erase(remove_if(clauses.begin(),clauses.end(),[&](const V& b){return includes(b.begin(),b.end(),a.begin(),a.end());}),clauses.end());
        clauses.push_back(a);
    }
    V lower(m),witness(m,INF);
    for(int s=0;s<m;s++){
        lower[s]=matrix[prev][s]+1;
        for(const V &c:clauses){int best=INF;for(int i:c)best=min(best,matrix[s][i]+matrix[prev][i]+1);
                               lower[s]=max(lower[s],best);}
    }
    int complete=0,visits=0;
    if(clauses.size()<=62){
        using U=uint64_t;vector<U> masks(m);for(int k=0;k<(int)clauses.size();k++)for(int j:clauses[k])masks[j]|=U(1)<<k;
        U full=(U(1)<<clauses.size())-1;struct State{int at,step;U mask;};
        vector<unordered_set<U>> visited(m);vector<State> q{{prev,1,0}};visited[prev].insert(0);
        int found=0,reachable=count_if(matrix[prev].begin(),matrix[prev].end(),[](int d){return d<INF;});
        for(size_t i=0;i<q.size()&&(int)i<effort;i++){
            auto state=q[i];visits++;
            if(state.mask==full&&witness[state.at]==INF){
                witness[state.at]=state.step;found++;
                if(found==reachable){complete=1;break;}
            }
            for(int j:adj[state.at]){
                U next=state.mask|masks[j];if(visited[j].insert(next).second)q.push_back({j,state.step+1,next});
            }
            if(i+1==q.size())complete=1;
        }
    }
    array<V,5> lo,hi;
    for(int s=0;s<5;s++){
        lo[s]=open.distances(sites[s]);hi[s]=known.distances(sites[s]);
        for(int a=0;a<9;a++){int u=a==8?p:known.edges[p][a];local[s*9+a]=u<0?INF:lo[s][u];}
    }
    int count_out=0;
    for(int j=0;j<m;j++)if(matrix[prev][j]<INF){
        int s=all[j],*row=cands+25*count_out++;row[0]=s;row[1]=matrix[prev][j];row[2]=matrix[cur][j];
        row[3]=witness[j]<INF?witness[j]:lower[j];row[4]=witness[j];row[5]=(s==oldguess);row[6]=(witness[j]<INF);
        for(int k=0;k<5;k++){row[7+k]=lo[k][s];row[12+k]=hi[k][s];}
        auto d=known.distances(s);
        for(int a=0;a<8;a++){int u=known.edges[p][a];row[17+a]=u<0?0:d[p]-d[u];}
    }
    for(int k=0;k<5;k++)for(int j=0;j<5;j++){
        local[45+k*5+j]=lo[k][sites[j]];
        local[70+k*5+j]=hi[k][sites[j]];
    }
    info[0]=oldguess;info[1]=dist[oldguess];info[2]=shown-hitsbest;info[3]=complete;info[4]=visits;info[5]=(int)clauses.size();
    return count_out;
}
