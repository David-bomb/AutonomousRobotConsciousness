// Resource infeasibility in an optimistic map. Sensor anchors give lower bounds
// for paths that pass either of the two observed positions.
#include <algorithm>
#include <array>
#include <memory>
#include <queue>
#include <string>
#include <vector>
using namespace std;
namespace {
constexpr int INF=10000;
using Arr=array<int,5>;
static const int dx[8]={0,1,0,-1,1,1,-1,-1},dy[8]={-1,0,1,0,-1,1,1,-1};
struct Atlas {
    string map;int w,h;Arr site;vector<array<int,8>> edge;array<vector<int>,5> lower;
    Atlas(const char*m,int W,int H,int goal):map(m),w(W),h(H),edge(W*H){
        site.fill(-1);site[0]=goal;int f=1,r=3;
        for(int p=0;p<w*h;p++){
            edge[p].fill(-1);
            if(m[p]=='F')site[f++]=p;
            if(m[p]=='R')site[r++]=p;
            if(m[p]=='#'||p%w==0||p%w==w-1||p/w==0||p/w==h-1)continue;
            for(int a=0;a<8;a++){
                int x=p%w+dx[a],y=p/w+dy[a],q=y*w+x;
                if(x>0&&x<w-1&&y>0&&y<h-1&&m[q]!='#'&&m[p/w*w+x]!='#'&&m[y*w+p%w]!='#')edge[p][a]=q;
            }
        }
        for(int i=0;i<5;i++)lower[i]=dist(site[i],-1,-1,0,0);
    }
    vector<int> dist(int target,int a,int b,int da,int db)const{
        vector<int>d(w*h,INF);priority_queue<pair<int,int>> pending;
        auto seed=[&](int p,int v){if(p>=0&&d[p]>v){d[p]=v;pending.emplace(-v,p);}};
        seed(target,0);seed(a,da);seed(b,db);
        while(!pending.empty()){
            auto [minus,p]=pending.top();pending.pop();int cur=-minus;
            if(cur!=d[p])continue;
            for(int q:edge[p])if(q>=0&&q!=a&&q!=b)seed(q,cur+1);
        }
        return d;
    }
};
bool can_finish(const Arr& first,const array<Arr,5>& links,int fuel,int hp,int on){
    if(on==0)return true;
    if(on==1||on==2)fuel=100;
    if(on==3||on==4)hp=200;
    if(min(fuel,hp)<=0)return false;
    struct Node{int at,f,h;};
    vector<Node> pending{{-1,fuel,hp}};array<vector<pair<int,int>>,5> visited;
    for(size_t k=0;k<pending.size();k++){
        auto [at,f,h]=pending[k];auto& ds=at<0?first:links[at];
        if(ds[0]<=min(f,h))return true;
        for(int j=1;j<5;j++){
            int d=ds[j];if(!d||at==j||d>min(f,h))continue;
            int nf=j<3?100:f-d,nh=j<3?h-d:200;
            if(min(nf,nh)<=0)continue;
            auto& seen=visited[j];
            if(any_of(seen.begin(),seen.end(),[&](auto ab){return ab.first>=nf&&ab.second>=nh;}))continue;
            seen.erase(remove_if(seen.begin(),seen.end(),[&](auto ab){return nf>=ab.first&&nh>=ab.second;}),seen.end());
            seen.emplace_back(nf,nh);pending.push_back({j,nf,nh});
        }
    }
    return false;
}
}
extern "C" __declspec(dllexport) void admissible(const char*m,int w,int h,int pos,int prev,int goal,int fuel,int health,
    int fd,int rd,int pf,int pr,int* out){
    static unique_ptr<Atlas> cache;
    if(!cache||cache->map!=m||cache->w!=w||cache->h!=h||cache->site[0]!=goal)cache=make_unique<Atlas>(m,w,h,goal);
    auto& b=*cache;
    array<vector<int>,5> bounds;array<Arr,5> link;
    bounds[0]=b.lower[0];
    for(int j=1;j<5;j++){
        int da=max(b.lower[j][pos],j<3?fd:rd),db=prev<0?0:max(b.lower[j][prev],j<3?pf:pr);
        bounds[j]=b.dist(b.site[j],pos,prev,da,db);
    }
    for(int i=0;i<5;i++)for(int j=0;j<5;j++)link[i][j]=max(bounds[j][b.site[i]],bounds[i][b.site[j]]);
    for(int i=0;i<8;i++){
        int q=b.edge[pos][i];int* o=out+6*i;
        if(q<0)continue;
        Arr d;int on=-1;
        for(int j=0;j<5;j++){d[j]=bounds[j][q];if(q==b.site[j])on=j;}
        o[0]=1;o[1]=can_finish(d,link,fuel-1,2*health-1,on);
        o[2]=d[0];o[3]=min(d[1],d[2]);o[4]=min(d[3],d[4]);o[5]=on+1;
    }
}
