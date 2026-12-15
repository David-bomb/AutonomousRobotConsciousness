// Vectorized training simulator. Only goal_input is used by the released policy.
#include "goal_data.cpp"
#include <memory>
#include <limits>
namespace {
struct Town {
    string grid;
    int w,h,start,initial_f,initial_h;
    array<int,5> site{};
    vector<array<short,8>> edge;
    array<vector<short>,5> distance;
    Town(const char* map,int W,int H,int F,int HP):grid(map),w(W),h(H),initial_f(F),initial_h(HP),edge(w*h) {
        int f=0,r=2;
        for(int u=0;u<w*h;u++){
            edge[u].fill(-1);
            if(grid[u]=='#')continue;
            if(grid[u]=='A')start=u;
            if(grid[u]=='F')site[f++]=u;
            if(grid[u]=='R')site[r++]=u;
            if(grid[u]=='B')site[4]=u;
            for(int a=0;a<8;a++){
                int v=u+dx[a]+w*dy[a];
                if(grid[v]!='#' && grid[u+dx[a]]!='#' && grid[u+w*dy[a]]!='#')edge[u][a]=short(v);
            }
        }
        for(int k=0;k<5;k++){
            auto& d=distance[k];d.assign(w*h,16000);vector<int> q{site[k]};d[site[k]]=0;
            for(size_t i=0;i<q.size();i++)for(int v:edge[q[i]])if(v>=0 && d[v]==16000){
                d[v]=d[q[i]]+1;q.push_back(v);
            }
        }
    }
    int cost(int p,int f,int hp,int phase,int depth,int limit=1000)const{
        int b=distance[4][p];
        if(!b)return 0;
        if(min(f,hp)<=0)return 1000;
        int budget=min(f,2*hp-phase);
        if(b<=budget)return b;
        if(!depth || b>=limit)return 1000;
        int best=limit;
        for(int k=0;k<4;k++){
            int n=distance[k][p];
            if(!n || n>budget || n+distance[4][site[k]]>=best)continue;
            int nf=k<2?100:f-n,nh=k<2?hp-(phase+n)/2:100;
            if(nf<=0 || nh<=0)continue;
            int tail=cost(site[k],nf,nh,(phase+n)%2,depth-1,best-n);
            best=min(best,n+tail);
        }
        return best<limit?best:1000;
    }
};
vector<unique_ptr<Town>> towns;
struct Driver{
    int world=0,p=0,f=0,hp=0,t=0,last=-1,old[2]={-1,-1},perm[8],mask[8];
    bool fuel=false,repair=false;
    string memory;
    const Town& map()const{return *towns[world];}
    void observe(){
        auto& m=map();
        for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++){
            int v=p+i+m.w*j;memory[v]=m.grid[v]=='A'?'.':m.grid[v];
        }
    }
    void start(int w){
        world=w;auto& m=map();p=m.start;f=m.initial_f;hp=m.initial_h;t=0;last=-1;old[0]=old[1]=-1;
        fuel=repair=false;memory.assign(m.w*m.h,'?');
        for(int k=0;k<4;k++)memory[m.site[k]]=k<2?'F':'R';
        observe();
    }
    int gauge(int k)const{return min(map().distance[2*k][p],map().distance[2*k+1][p]);}
    void pack(uint8_t* input,uint8_t* legal,uint8_t* optimal){
        auto& m=map();int now[2]={gauge(0),gauge(1)};
        goal_input(memory.c_str(),m.w,m.h,p,m.site.data(),now,old,last<0?0:dx[last],last<0?0:dy[last],f,hp,input,perm);
        int best=1000;
        for(int a=0;a<8;a++){
            int v=m.edge[p][a];legal[perm[a]]=v>=0;mask[a]=1000;
            if(v<0)continue;
            char c=m.grid[v];int nf=c=='F'?100:f-1,nh=c=='R'?100:hp-t%2;
            mask[a]=m.cost(v,nf,nh,(t+1)%2,4);
            best=min(best,mask[a]);
        }
        for(int a=0;a<8;a++) optimal[perm[a]]=best<1000&&mask[a]==best;
    }
    int step(int a){
        auto& m=map();old[0]=gauge(0);old[1]=gauge(1);
        int next=m.edge[p][a];if(next<0)return -3;
        last=a;p=next;t++;f--;if(t%2==0)hp--;char c=m.grid[p];
        if(c=='F'){fuel=true;f=100;}if(c=='R'){repair=true;hp=100;}
        observe();
        if(c=='B')return 1;
        if(f<=0||hp<=0||t>=8*m.w*m.h)return -1;
        return 0;
    }
    int guide()const{
        auto& m=map();
        int best=1000,which=-1;
        for(int a=0;a<8;a++){
            int v=m.edge[p][a];if(v<0)continue;
            char c=m.grid[v];
            int value=m.cost(v,c=='F'?100:f-1,c=='R'?100:hp-t%2,(t+1)%2,4);
            if(value<best){best=value;which=a;}
        }
        if(which>=0)return which;
        int urgent=f-gauge(0)<=2*hp-t%2-gauge(1)?0:1;
        int target=m.distance[urgent*2][p]<=m.distance[urgent*2+1][p]?urgent*2:urgent*2+1;
        for(int a=0;a<8;a++){int v=m.edge[p][a];if(v>=0&&m.distance[target][v]<m.distance[target][p])return a;}
        for(int a=0;a<8;a++)if(m.edge[p][a]>=0)return a;
        return -1;
    }
};
vector<Driver> robots;
mt19937 generator(918735);
bool audit_enabled=false;
vector<int> last_trace;
}
extern "C" __declspec(dllexport) void vector_add(const char* map,int w,int h,int f,int hp){
    towns.emplace_back(make_unique<Town>(map,w,h,f,hp));
}
extern "C" __declspec(dllexport) void vector_reset(int n,int seed){
    generator.seed(seed);robots.resize(n);for(auto& r:robots)r.start(generator()%towns.size());
}
extern "C" __declspec(dllexport) void vector_observe(uint8_t* x,uint8_t* legal,uint8_t* optimal){
    for(size_t i=0;i<robots.size();i++)robots[i].pack(x+dims*i,legal+8*i,optimal+8*i);
}
extern "C" __declspec(dllexport) void vector_step(const int* moves,int* terminal,float* reward,int* steps){
    if(audit_enabled)last_trace.clear();
    for(size_t i=0;i<robots.size();i++){
        auto& r=robots[i];int a=0;while(a<8 && r.perm[a]!=moves[i])a++;
        if(a==8 || r.map().edge[r.p][a]<0){terminal[i]=-3;return;}
        if(audit_enabled&&i==0)last_trace.push_back(a);
        int status=r.step(a);steps[i]=1;
        if(!status && r.fuel && r.repair){
            // The terminal training reward requires actual arrival at B; the train-only
            // privileged continuation issues ordinary legal moves charged by the same simulator.
            while(!status){
                int g=r.guide();if(g<0){terminal[i]=-3;return;}
                if(audit_enabled&&i==0)last_trace.push_back(g);
                status=r.step(g);steps[i]++;
            }
        }
        terminal[i]=status;reward[i]=status==1?1.f:status==-1?-1.f:-.001f;
        if(status)r.start(generator()%towns.size());
    }
}
extern "C" __declspec(dllexport) void vector_audit_start(int world){
    audit_enabled=true;robots.resize(1);robots[0].start(world);
}
extern "C" __declspec(dllexport) int vector_audit_trace(int* output,int capacity){
    if(int(last_trace.size())>capacity)return -1;
    copy(last_trace.begin(),last_trace.end(),output);return int(last_trace.size());
}
