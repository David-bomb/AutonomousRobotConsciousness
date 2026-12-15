// Training only. No symbol from this library is loaded by the driving policy.
#include <algorithm>
#include <array>
#include <queue>
#include <vector>
#include <cstring>
using namespace std;
constexpr int INF=9999;
static int w,h,n,sites[5],need[5][2],limit;
static bool lengths_ready=false;
static int completed[800];
static vector<int> tag;
static vector<array<int,8>> edges;
static vector<array<int,2>> legs[5];
static const int dx[8]={0,1,0,-1,1,1,-1,-1},dy[8]={-1,0,1,0,-1,1,1,-1};

static bool allowed(int j,int f,int hp,int phase,int length){
    if(length>min(f,2*hp-phase)) return false;
    if(j==4) return true;
    int remainder=j<2?hp-(phase+length)/2:f-length;
    return remainder>=need[j][(phase+length)%2];
}
static bool continuation(int from,int fuel,int hp,int phase){
    if(from==4) return true;
    if(min(fuel,hp)<1) return false;
    for(int j=0;j<5;j++) for(auto d:legs[j][sites[from]])
        if(allowed(j,fuel,hp,phase,d)) return true;
    return false;
}

extern "C" __declspec(dllexport) int setup(const char *grid,int width,int height){
    w=width;h=height;n=w*h;limit=8*n;lengths_ready=false;
    int k=0;for(char s: {'F','R','B'}) for(int p=0;p<n;p++) if(grid[p]==s){if(k==5)return -1;sites[k++]=p;}
    if(k!=5)return -1;
    tag.assign(n,-1);for(int j=0;j<5;j++)tag[sites[j]]=j;
    edges.assign(n,{});for(auto &e:edges)e.fill(-1);
    auto road=[&](int x,int y){return x>=0&&y>=0&&x<w&&y<h&&grid[y*w+x]!='#';};
    for(int p=0;p<n;p++)if(grid[p]!='#') for(int a=0;a<8;a++){
        int x=p%w,y=p/w,xx=x+dx[a],yy=y+dy[a];
        if(road(xx,yy)&&(!dx[a]||!dy[a]||(road(x,yy)&&road(xx,y))))edges[p][a]=yy*w+xx;
    }
    for(int j=0;j<5;j++){
        auto &d=legs[j];d.assign(n,{INF,INF});
        queue<pair<int,int>> q;
        for(int v:edges[sites[j]])if(v>=0){d[v][1]=1;q.push({v,1});}
        while(!q.empty()){
            auto [p,par]=q.front();q.pop();
            if(tag[p]>=0)continue;
            for(int v:edges[p])if(v>=0&&d[v][1-par]==INF){
                d[v][1-par]=d[p][par]+1;q.push({v,1-par});
            }
        }
    }
    for(auto &a:need)for(int &x:a)x=INF;
    bool change=true;
    while(change){
        change=false;
        for(int j=0;j<4;j++)for(int par=0;par<2;par++){
            int low=1,high=min(101,need[j][par]);
            while(low<high){
                int mid=(low+high)/2;
                if(continuation(j,j<2?100:mid,j<2?mid:100,par))high=mid;else low=mid+1;
            }
            if(low<need[j][par]&&low<=100){need[j][par]=low;change=true;}
        }
    }
    return 0;
}

static int state_id(int j,int par,int remaining){return (2*j+par)*100+remaining-1;}
static void finish_lengths(){
    vector<vector<pair<int,int>>> incoming(800);
    priority_queue<pair<int,int>,vector<pair<int,int>>,greater<pair<int,int>>> pending;
    fill(completed,completed+800,INF);
    for(int j=0;j<4;j++)for(int par=0;par<2;par++)for(int resource=1;resource<=100;resource++){
        int id=state_id(j,par,resource);
        int f=j<2?100:resource,hp=j<2?resource:100;
        for(int target=0;target<5;target++)for(int d:legs[target][sites[j]]){
            if(!allowed(target,f,hp,par,d))continue;
            if(target==4){
                if(d<completed[id]){completed[id]=d;pending.push({d,id});}
            }else{
                int left=target<2?hp-(par+d)/2:f-d;
                incoming[state_id(target,(par+d)%2,left)].push_back({id,d});
            }
        }
    }
    while(!pending.empty()){
        auto [d,id]=pending.top();pending.pop();if(d!=completed[id])continue;
        for(auto [src,leg]:incoming[id])if(d+leg<completed[src]){
            completed[src]=d+leg;pending.push({d+leg,src});
        }
    }
    lengths_ready=true;
}

extern "C" __declspec(dllexport) void finish(int pos,int fuel,int hp,int steps,short *out){
    if(!lengths_ready)finish_lengths();
    int phase=steps%2;
    for(int a=0;a<8;a++)for(int j=0;j<5;j++){
        int p=edges[pos][a],best=INF;
        if(p>=0&&(tag[p]<0||tag[p]==j))for(int parity=0;parity<2;parity++){
            int d=tag[p]==j?1:1+legs[j][p][parity];
            if(!allowed(j,fuel,hp,phase,d))continue;
            int r=j<2?hp-(phase+d)/2:fuel-d;
            int total=d+(j==4?0:completed[state_id(j,(phase+d)%2,r)]);
            if(total+steps<=limit)best=min(best,total);
        }
        out[a*5+j]=best;
    }
}

extern "C" __declspec(dllexport) void requirements(short *out){
    for(int j=0;j<4;j++)for(int phase=0;phase<2;phase++)out[2*j+phase]=need[j][phase];
}

// A physical two-step debit consumes two fuel and one health and preserves phase.
// Layout [a,j,:] = distance, maximum pre-contact debit /2, post-contact debit /2,
// surplus nonrenewed resource in ticks beyond the minimum necessary at this site.
extern "C" __declspec(dllexport) void labels(int pos,int fuel,int hp,int steps,short *out){
    int phase=steps%2;
    for(int a=0;a<8;a++)for(int j=0;j<5;j++){
        auto *row=out+(a*5+j)*4;
        row[0]=INF;row[1]=row[2]=row[3]=-1;
        int p=edges[pos][a];if(p<0||(tag[p]>=0&&tag[p]!=j))continue;
        for(int parity=0;parity<2;parity++){
            int d=tag[p]==j?1:1+legs[j][p][parity];
            if(d>=INF)continue;
            row[0]=min<int>(row[0],d);
            if(!allowed(j,fuel,hp,phase,d)||steps+d>limit)continue;
            int f=fuel-d,health=hp-(phase+d)/2,par=(phase+d)%2;
            int slack=min(fuel-d,2*hp-phase-d);
            int stock=slack;
            if(j<2){stock=2*(health-need[j][par]);slack=min(slack,stock);}
            else if(j<4){stock=f-need[j][par];slack=min(slack,stock);}
            row[1]=max<int>(row[1],slack/2);row[3]=max<int>(row[3],stock);
            if(j==4){row[2]=0;continue;}
            if(j<2)f=100;else health=100;
            int lo=0,hi=min(f/2,(2*health-par)/2);
            while(lo<hi){
                int m=(lo+hi+1)/2;
                if(continuation(j,f-2*m,health-m,par))lo=m;else hi=m-1;
            }
            row[2]=max<int>(row[2],lo);
        }
    }
}
