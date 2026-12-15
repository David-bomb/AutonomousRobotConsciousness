// Action features on the robot's observed grid. Every cached field depends only on grid and goal.
#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <vector>
namespace {
using namespace std;
constexpr int INF=20000;
constexpr int dx[]={0,1,0,-1,1,1,-1,-1};
constexpr int dy[]={-1,0,1,0,-1,1,1,-1};
struct Field {
    vector<int> d, first;
};
struct Route {
    int origin, fuel, health, steps, first;
};
struct Graph {
    string map;
    int w=0,h=0,goal=-1;
    vector<array<int,8>> edges;
    vector<int> sites,windows,visible,optimistic;
    vector<Field> stations;
    vector<int> required;
    Field distances(int start, const vector<array<int,8>>& adj) const {
        Field f{vector<int>(map.size(),INF),vector<int>(map.size(),-1)};
        vector<int> queue{start};
        f.d[start]=0;
        for(size_t i=0;i<queue.size();++i){
            int u=queue[i];
            for(int a=0;a<8;++a){
                int v=adj[u][a];
                if(v<0||f.d[v]!=INF)continue;
                f.d[v]=f.d[u]+1;
                f.first[v]=u==start?a:f.first[u];
                queue.push_back(v);
            }
        }
        return f;
    }
    void build(const char* grid,int width,int height,int g){
        if(w==width&&h==height&&goal==g&&map==grid)return;
        w=width;h=height;goal=g;map=grid;sites.clear();windows.clear();visible.clear();stations.clear();
        edges.resize(map.size());
        vector<array<int,8>> upper(map.size());
        auto can=[&](int p){return map[p]!='#' && p%w && p%w!=w-1 && p/w && p/w!=h-1;};
        for(int u=0;u<int(map.size());++u){
            edges[u].fill(-1);upper[u].fill(-1);
            if(!can(u))continue;
            if(map[u]=='F'||map[u]=='R')sites.push_back(u);
            int unknown=0;
            for(int a=0;a<8;++a){
                int v=u+dx[a]+w*dy[a], i=u+dx[a],j=u+w*dy[a];
                unknown+=map[v]=='?';
                if(!can(v)||!can(i)||!can(j))continue;
                upper[u][a]=v;
                if(map[u]!='?'&&map[v]!='?'&&map[i]!='?'&&map[j]!='?')edges[u][a]=v;
            }
            if(unknown&&map[u]!='?'){windows.push_back(u);visible.push_back(unknown);}
        }
        optimistic=distances(g,upper).d;
        for(int s:sites)stations.push_back(distances(s,edges));
        required.assign(sites.size(),INF);
        for(size_t i=0;i<sites.size();++i){
            for(size_t j=0;j<sites.size();++j){
                int d=stations[i].d[sites[j]];
                if(map[sites[i]]!=map[sites[j]]&&d<=50)
                    required[i]=min(required[i],d);
            }
        }
        for(bool changed=true;changed;){
            changed=false;
            for(size_t i=0;i<sites.size();++i){
                for(size_t j=0;j<sites.size();++j){
                    if(i==j)continue;
                    bool fuel=map[sites[i]]=='F',same=map[sites[i]]==map[sites[j]];
                    int own=fuel?100:199, d=stations[i].d[sites[j]];
                    if(d>own||(!same&&own-d<required[j]))continue;
                    int need=d+(same?required[j]:0);
                    if(need<required[i]){required[i]=need;changed=true;}
                }
            }
        }
    }
    bool safe(int point,int fuel,int health)const{
        for(size_t j=0;j<sites.size();++j){
            int d=stations[j].d[point];
            bool isfuel=map[sites[j]]=='F';
            if(d<=min(fuel,health)&& (isfuel?health:fuel)-d>=max(1,required[j]))return true;
        }
        return false;
    }
};
thread_local Graph graph;
}

// Eight action scores per channel, maximum utility over reachable candidate paths.
// Channels: known feasible finish; renewable survey; approaching a renewable pair;
// exit-directed departure; fuel-supported survey; and minimum known goal distance.
extern "C" __declspec(dllexport) void survey_fields(const char* grid,int w,int h,int pos,int goal,
    int fuel,int health,const double* weight,double* score){
    using namespace std;
    graph.build(grid,w,h,goal);
    const auto current=graph.distances(pos,graph.edges);
    fill(score,score+8*6,-1e6);
    auto offer=[&](int channel,int a,double value){
        if(a>=0)score[channel*8+a]=max(score[channel*8+a],value);
    };
    vector<Route> routes{{-1,fuel,2*health-1,0,-1}};
    for(size_t index=0;index<routes.size();++index){
        Route r=routes[index];
        const Field& field=r.origin<0?current:graph.stations[r.origin];
        auto first=[&](int p){return r.first>=0?r.first:field.first[p];};
        int d=field.d[goal];
        if(d<=min(r.fuel,r.health))offer(0,first(goal),-(r.steps+d));
        for(size_t j=0;j<graph.sites.size();++j){
            int p=graph.sites[j],dist=field.d[p];
            if(!dist||dist>min(r.fuel,r.health))continue;
            int remaining_fuel=r.fuel-dist,remaining_health=r.health-dist;
            if(graph.map[p]=='F')remaining_fuel=100;
            else remaining_health=199;
            if(min(remaining_fuel,remaining_health)<=0)continue;
            if((graph.map[p]=='F'?remaining_health:remaining_fuel)>=graph.required[j])
                offer(2,first(p),-(r.steps+dist));
            bool dominated=false;
            for(auto other:routes)if(other.origin==int(j)&&other.steps<=r.steps+dist&&
                other.fuel>=remaining_fuel&&other.health>=remaining_health){dominated=true;break;}
            if(!dominated)routes.push_back({int(j),remaining_fuel,remaining_health,r.steps+dist,first(p)});
        }
        for(size_t i=0;i<graph.windows.size();++i){
            int p=graph.windows[i], walk=field.d[p],a=first(p);
            if(!walk || walk>=min(r.fuel,r.health) || a<0)continue;
            int f=r.fuel-walk, hp=r.health-walk;
            if(graph.map[p]=='F')f=100;
            if(graph.map[p]=='R')hp=199;
            double eta=graph.optimistic[p],time=r.steps+walk;
            double utility=-time-weight[0]*eta+weight[1]*graph.visible[i];
            if(graph.safe(p,f,hp))offer(1,a,utility);
            int nearest=INF;
            for(size_t j=0;j<graph.sites.size();++j)if(graph.map[graph.sites[j]]=='F')
                nearest=min(nearest,graph.stations[j].d[p]);
            if(nearest<f && nearest<hp)offer(4,a,utility);
            double lack=max(0.,weight[2]*eta-min(f,hp));
            offer(3,a,-time-weight[3]*eta-weight[4]*lack+weight[5]*min(f,hp)+weight[1]*graph.visible[i]);
        }
    }
    for(int a=0;a<8;++a)if(graph.edges[pos][a]>=0)
        offer(5,a,-graph.optimistic[graph.edges[pos][a]]);
}
