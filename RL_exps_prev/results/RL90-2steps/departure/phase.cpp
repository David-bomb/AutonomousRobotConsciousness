// Features for the direct move scorer. All geometry comes from this observation's memory.
#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <queue>
#include <string>
#include <tuple>
#include <vector>
using namespace std;
namespace {
const int faraway=20000, width=14;
const int dx[8]={0,1,0,-1,1,1,-1,-1},dy[8]={-1,0,1,0,-1,1,1,-1};
using Field=vector<int>;
using Graph=vector<vector<pair<int,int>>>;
Field field(const Graph& g,int start){
    Field d(g.size(),faraway); d[start]=0;
    priority_queue<pair<int,int>,vector<pair<int,int>>,greater<pair<int,int>>> q;
    q.emplace(0,start);
    while(!q.empty()){
        auto [n,p]=q.top(); q.pop();
        if(n!=d[p])continue;
        for(auto [v,weight]: g[p]) if(n+weight<d[v]){
            d[v]=n+weight; q.emplace(d[v],v);
        }
    }
    return d;
}
struct Board{
    string map; int w,h; array<int,5> sites;
    vector<array<int,8>> edge;
    array<Field,5> known,forecast; Field gain,fringe;
    array<int,5> need;
    Board(const char* m,int W,int H,int goal):map(m),w(W),h(H),edge(w*h),gain(w*h){
        int fc=1,rc=3;
        sites.fill(-1); sites[0]=goal;
        Graph kg(w*h), fg(w*h);
        for(int p=0;p<w*h;p++){
            if(map[p]=='F')sites[fc++]=p;
            if(map[p]=='R')sites[rc++]=p;
            edge[p].fill(-1);
            if(map[p]=='#')continue;
            int x=p%w,y=p/w;
            for(int k=0;k<8;k++){
                int X=x+dx[k],Y=y+dy[k];
                if(X<=0||X>=w-1||Y<=0||Y>=h-1)continue;
                int v=Y*w+X, i=y*w+X,j=Y*w+x;
                gain[p]+=(map[v]=='?');
                if(map[v]=='#'||map[i]=='#'||map[j]=='#')continue;
                bool hidden=map[p]=='?'||map[v]=='?'||map[i]=='?'||map[j]=='?';
                if(!hidden){edge[p][k]=v; kg[p].emplace_back(v,1);}
                // Undisclosed diagonals seldom work in this training family of mazes.
                int price=hidden ? (k>=4?7:3) : 1;
                fg[p].emplace_back(v,price);
            }
            if(gain[p] && map[p]!='?')fringe.push_back(p);
        }
        for(int j=0;j<5;j++){
            known[j]=field(kg,sites[j]); forecast[j]=field(fg,sites[j]);
        }
        need.fill(faraway);
        for(int i=1;i<=2;i++)for(int j=3;j<=4;j++){
            int d=known[i][sites[j]];
            if(2*d<=100) {
                need[i]=min(need[i],d); need[j]=min(need[j],d);
            }
        }
        for(int iter=0;iter<5;iter++)for(int i=1;i<5;i++)for(int j=1;j<5;j++){
            if(i==j || need[j]>=faraway)continue;
            int d=known[i][sites[j]],maxrest=i<=2?100:199;
            if(d>=maxrest)continue;
            if((i<=2)==(j<=2)) need[i]=min(need[i],d+need[j]);
            else if(maxrest-d>=need[j]) need[i]=min(need[i],d);
        }
    }
    void from(int pos,Field &dist,Field &mask) const {
        dist.assign(w*h,faraway);mask.assign(w*h,0);
        Field q(w*h);int end=1;q[0]=pos;dist[pos]=0;
        for(int i=0;i<end;i++){
            int p=q[i];
            for(int a=0;a<8;a++){
                int v=edge[p][a];
                if(v<0)continue;
                int n=dist[p]+1,m=p==pos?(1<<a):mask[p];
                if(n<dist[v]){dist[v]=n; q[end++]=v;mask[v]=m;}
                else if(n==dist[v]) mask[v]|=m;
            }
        }
    }
};
struct Stop{int index,time,fuel,health,first;};
bool dominates(const Stop& a,const Stop& b){return a.time<=b.time&&a.fuel>=b.fuel&&a.health>=b.health;}
struct Best{
    double value=1.e20;int mask=0;
    void offer(double v,int m){
        if(!m)return;
        if(v<value-1.e-7){value=v;mask=m;}
        else if(abs(v-value)<1.e-7)mask|=m;
    }
};
void compute(const Board& b,int pos,int fuel,int health,double* out,int* state){
    Field dist,first;b.from(pos,dist,first);
    vector<Stop> opts{{-1,0,fuel,health,0}};
    array<vector<Stop>,5> accepted;
    array<Best,width> best;
    for(size_t k=0;k<opts.size();k++){
        auto s=opts[k];
        auto& road=s.index<0?dist:b.known[s.index];
        for(int j=1;j<5;j++){
            int v=b.sites[j],d=road[v];
            if(!d||d>min(s.fuel,s.health))continue;
            Stop t{j,s.time+d,j<=2?100:s.fuel-d,j>=3?199:s.health-d,s.index<0?first[v]:s.first};
            if(min(t.fuel,t.health)<=0)continue;
            if(any_of(accepted[j].begin(),accepted[j].end(),[&](auto a){return dominates(a,t);}))continue;
            accepted[j].erase(remove_if(accepted[j].begin(),accepted[j].end(),[&](auto a){return dominates(t,a);}),accepted[j].end());
            opts.push_back(t);accepted[j].push_back(t);
        }
    }
    bool sustainable=false;
    for(auto s:opts){
        auto& road=s.index<0?dist:b.known[s.index];
        if(s.index>=0 && (s.index<=2?s.health:s.fuel)>=b.need[s.index])sustainable=true;
        int d=road[b.sites[0]];
        if(d<=min(s.fuel,s.health))
            best[0].offer(s.time+d,s.index<0?first[b.sites[0]]:s.first);
    }
    if(!best[0].mask)for(auto s:opts){
        auto& road=s.index<0?dist:b.known[s.index];
        for(int p:b.fringe){
            int leg=road[p], time=s.time+leg, f=s.fuel-leg,h=s.health-leg;
            int m=s.index<0?first[p]:s.first;
            if(!m||min(f,h)<=0)continue;
            double goal=b.forecast[0][p],info=b.gain[p]*.075;
            bool safe=false;
            for(int j=1;j<5;j++){
                int back=b.known[j][p],rest=(j<=2?h:f)-back;
                // A unit of phase ambiguity is paid only when taking a new observation.
                // Known returns remain admissible throughout the trip back to a service.
                safe|=back<=f && back+2<=h && rest>=b.need[j]+(j<=2?2:0);
            }
            if(safe){
                best[1].offer(time + .01*goal-info,m);
                best[2].offer(time + .4*goal-info,m);
                best[3].offer(time + 1.01*goal-info,m);
                best[4].offer(time + 3.*goal-info,m);
            }
            double tail=goal+3*max(0.,goal-min(f,h));
            for(int j=1;j<5;j++){
                int leg2=b.forecast[j][p],left=j<=2?min(100,h-leg2):min(199,f-leg2);
                double rest=b.forecast[0][b.sites[j]];
                tail=min(tail,leg2+rest+3*max(0,leg2-min(f,h))+3*max(0.,rest-left));
            }
            best[5].offer(time+tail-info,m);
            best[6].offer(time+.35*tail-info,m);
            best[7].offer(time+goal+2*max(0.,goal-min(f,h))-info,m);
            best[8].offer(time+.5*goal+4*max(0.,goal-min(f,h))-info,m);
            best[9].offer(time+goal+.02*max(0,100-f)-info,m);
            best[10].offer(time+.5*goal-info,m);
            best[11].offer(time+goal+.3*max(0,90-f)+.2*max(0,110-h)-info,m);
            best[12].offer(time+goal+1.3*max(0,90-f)+.7*max(0,110-h)-info,m);
            best[13].offer(time+tail+.25*goal-info,m);
        }
    }
    for(int i=0;i<width;i++)for(int a=0;a<8;a++)out[a*width+i]=(best[i].mask>>a)&1;
    state[0]=best[0].mask!=0; state[1]=sustainable;state[2]=best[1].mask!=0;
    state[3]=0;for(int a=0;a<8;a++) if(b.edge[pos][a]>=0)state[3]|=1<<a;
}
}
extern "C" __declspec(dllexport) void survey(const char* map,int w,int h,int pos,int goal,int fuel,int health,double* values,int* state){
    // This cache has exactly the same semantics as constructing Board on every call.
    static unique_ptr<Board> board;
    if(!board||board->map!=map||board->w!=w||board->h!=h||board->sites[0]!=goal)
        board=make_unique<Board>(map,w,h,goal);
    compute(*board,pos,fuel,2*health-1,values,state);
}
