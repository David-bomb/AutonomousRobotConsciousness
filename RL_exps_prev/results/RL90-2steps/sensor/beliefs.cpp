// Conditional samples of a road graph given only observed cell types.
// Each completed graph contributes predicted changes of both measured distances.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>
using namespace std;
namespace {
const int dx[]={0,1,0,-1,1,1,-1,-1},dy[]={-1,0,1,0,-1,1,1,-1};
struct Rng {
    uint32_t state;
    uint32_t next(){ state^=state<<13;state^=state>>17;return state^=state<<5; }
    int get(int n){return next()%n;}
};
struct DSU{
    vector<int> parent;
    DSU(int n):parent(n,-1){}
    int find(int u){while(parent[u]>=0){if(parent[parent[u]]>=0)parent[u]=parent[parent[u]];u=parent[u];}return u;}
    bool join(int x,int y){x=find(x);y=find(y);if(x==y)return false;if(parent[x]>parent[y])swap(x,y);parent[x]+=parent[y];parent[y]=x;return true;}
};
struct Edge{int left,right,mid;};
}
#ifdef MISSION
extern "C" __declspec(dllexport) void mission_beliefs(const char* map,int w,int h,int pos,int old,const int* targets,const int* curr,const int* prior,int draws,const int* stocks,float* out){
#else
extern "C" __declspec(dllexport) void beliefs(const char* map,int w,int h,int pos,int old,const int* targets,const int* curr,const int* prior,int draws,float* out){
#endif
    const int n=w*h; vector<char> base(n); vector<Edge> candidates; vector<int> odd,intersections;
    DSU fixed(n);int knownEven=0,openEven=0;uint32_t seed=2166136261u;
    for(int y=0;y<h;y++)for(int x=0;x<w;x++){
        int u=y*w+x; char c=map[u];seed=(seed^(unsigned char)c)*16777619u;
        base[u]=c!='#' && (c!='?' || (x%2&&y%2));
        if(x>0&&x+1<w&&y>0&&y+1<h){
            if((x&1)&&(y&1))odd.push_back(u);
            if(!(x&1)&&!(y&1)){if(c=='?')intersections.push_back(u);else{knownEven++;openEven+=c!='#';}}
        }
    }
    for(int u=0;u<n;u++)if(base[u]){if(u%w && base[u-1])fixed.join(u,u-1);if(u>=w&&base[u-w])fixed.join(u,u-w);}
    for(int u:odd){for(int jump:{1,w}){
        int z=u+jump,v=u+2*jump;if((jump==1 && u%w+2>=w-1)||(jump==w&&u/w+2>=h-1))continue;
        if(map[z]=='?')candidates.push_back({u,v,z});
    }}
    // A station visible by its coordinates can stand in the interior of a room.
    // Expose the surrounding lanes as candidates even far from the observed window.
    vector<int> special;
    for(int u=0;u<n;u++)if(map[u]!='?'&&base[u] && !(u%w%2) && !(u/w%2))special.push_back(u);
#ifdef MISSION
    const int stride=40;double mission_total[2]={},mission_top[2]={-1e9,-1e9};
#else
    const int stride=44;
#endif
    fill(out,out+8*stride,0.f); if(draws<1)return;
    Rng rng{seed ? seed:1};vector<int> queue(n),fields[2]={vector<int>(n),vector<int>(n)};
    vector<array<int,8>> adj(n);vector<int> degree(n); vector<int> order(candidates.size());iota(order.begin(),order.end(),0);
    double totals[2][4]={}; double top[2][4];for(auto& z:top)fill(z,z+4,-1e9);
    for(int world=0;world<draws;world++){
        auto open=base;DSU dsu=fixed;for(int i=(int)order.size()-1;i>0;i--)swap(order[i],order[rng.get(i+1)]);
        for(int u:special){for(int shift:{-1,1,-w,w})if(map[u+shift]=='?' && rng.get(4)!=0)open[u+shift]=1;}
        double roomRate = double(openEven+1)/(knownEven+35);
        // Two topology regimes give different prior likelihoods to long detours.
        int loopPct=world%4==0?14:world%4==1?4:1;
        for(int i:order){const auto&e=candidates[i];if(open[e.mid])dsu.join(e.left,e.right);}
        if(world%2==0){
            for(int i:order){const auto&e=candidates[i];if(dsu.join(e.left,e.right)||rng.get(100)<loopPct)open[e.mid]=1;}
        }else{
            // Random depth-first search on connected observed components.
            vector<vector<pair<int,int>>> edges(n);
            for(int i:order){const auto&e=candidates[i];int u=dsu.find(e.left),v=dsu.find(e.right);if(u!=v){edges[u].push_back({v,i});edges[v].push_back({u,i});}}
            vector<char> visited(n);vector<int> stack;vector<int> cursor(n);int start=dsu.find(odd[rng.get((int)odd.size())]);stack.push_back(start);visited[start]=1;
            while(!stack.empty()){
                int u=stack.back();if(cursor[u]==edges[u].size()){stack.pop_back();continue;}
                auto entry=edges[u][cursor[u]++];if(visited[entry.first])continue;
                open[candidates[entry.second].mid]=1;visited[entry.first]=1;stack.push_back(entry.first);
            }
            for(int i:order)if(rng.get(100)<loopPct)open[candidates[i].mid]=1;
        }
        for(int u:intersections)if(rng.get(10000)<10000*roomRate)open[u]=1;
        for(int u=0;u<n;u++){degree[u]=0;if(!open[u])continue;int x=u%w,y=u/w;
            for(int a=0;a<8;a++){int X=x+dx[a],Y=y+dy[a];if(X<0||Y<0||X>=w||Y>=h)continue;int v=Y*w+X;
                if(open[v]&&open[y*w+X]&&open[Y*w+x])adj[u][degree[u]++]=v;}}
        int err[2],chg[2];
        for(int k=0;k<2;k++){
            auto& field=fields[k];fill(field.begin(),field.end(),5000);int end=0;
            for(int s=0;s<2;s++){int u=targets[1+2*k+s];queue[end++]=u;field[u]=0;}
            for(int j=0;j<end;j++){int u=queue[j];for(int e=0;e<degree[u];e++){int v=adj[u][e];if(field[v]==5000){field[v]=field[u]+1;queue[end++]=v;}}}
            err[k]=min(80,abs(field[pos]-curr[k])); chg[k]=prior[k]<0?0:min(3,abs((field[pos]-field[old])-(curr[k]-prior[k])));
        }
#ifdef MISSION
        vector<vector<int>> lengths(5,vector<int>(n,5000));
        for(int site=0;site<5;site++){
            auto &ds=lengths[site];int end=1;queue[0]=targets[site];ds[targets[site]]=0;
            for(int j=0;j<end;j++){int u=queue[j];for(int e=0;e<degree[u];e++){int v=adj[u][e];if(ds[v]==5000){ds[v]=ds[u]+1;queue[end++]=v;}}}
        }
        int length[8][3],safety[8][3];
        bool legal[8]={};
        for(int a=0;a<8;a++){
            fill(length[a],length[a]+3,500);fill(safety[a],safety[a]+3,-100);
            int u=pos+dy[a]*w+dx[a];for(int e=0;e<degree[pos];e++)if(u==adj[pos][e])legal[a]=true;
            if(!legal[a])continue;
            auto route=[&](int kind,int total,int slack){safety[a][kind]=max(safety[a][kind],slack);if(slack>=0)length[a][kind]=min(length[a][kind],total);};
            int direct=1+lengths[0][u];route(2,direct,min(stocks[0],stocks[1])-direct);
            for(int i=1;i<=4;i++){
                int kind=(i-1)/2,other=1-kind;
                int first=max(1,1+curr[kind]+lengths[i][u]-fields[kind][pos]);
                int initial=min(stocks[kind]-first,stocks[other]-first-1);
                int f=kind==0?100:stocks[0]-first,hp=kind==1?200:stocks[1]-first;
                int finish=lengths[0][targets[i]];
                route(kind,first+finish,min(initial,min(f,hp)-finish));
                for(int j=1+2*other;j<=2+2*other;j++){
                    int leg=lengths[j][targets[i]],end=lengths[0][targets[j]];
                    int second=min((other==0?f:hp)-leg,(other==0?hp:f)-leg-1);
                    int last_f=other==0?100:f-leg,last_h=other==1?200:hp-leg;
                    route(kind,first+leg+end,min(initial,min(second,min(last_f,last_h)-end)));
                }
            }
        }
        int smallest[3]={500,500,500},safest[3]={-100,-100,-100},overall=500,risk=-100;
        for(int a=0;a<8;a++)if(legal[a])for(int k=0;k<3;k++){smallest[k]=min(smallest[k],length[a][k]);safest[k]=max(safest[k],safety[a][k]);overall=min(overall,length[a][k]);risk=max(risk,safety[a][k]);}
        for(int mode=0;mode<2;mode++){
            double lw=-(mode?.7:.22)*(err[0]+err[1])-(mode?1.8:.7)*(chg[0]+chg[1]);
            if(lw>mission_top[mode]){float factor=(float)exp(mission_top[mode]-lw);mission_total[mode]*=factor;for(int a=0;a<8;a++)for(int i=0;i<20;i++)out[a*stride+20*mode+i]*=factor;mission_top[mode]=lw;}
            float weight=(float)exp(lw-mission_top[mode]);mission_total[mode]+=weight;
            for(int a=0;a<8;a++)if(legal[a]){
                float *row=out+a*stride+20*mode;int shortest=*min_element(length[a],length[a]+3),safe=*max_element(safety[a],safety[a]+3);
                row[0]+=weight*(shortest<500);row[1]+=weight*(shortest==overall&&shortest<500);row[2]+=weight*(safe==risk);
                row[3]+=weight*max(-1.f,min(1.f,safe/15.f));row[4]+=weight*max(-1.f,min(0.f,(overall-shortest)/6.f));
                for(int k=0;k<3;k++){
                    float* outk=row+5+5*k;outk[0]+=weight*(length[a][k]<500);outk[1]+=weight*(length[a][k]==smallest[k]&&smallest[k]<500);
                    outk[2]+=weight*(length[a][k]==overall&&overall<500);outk[3]+=weight*(safety[a][k]==safest[k]);outk[4]+=weight*max(-1.f,min(1.f,safety[a][k]/12.f));
                }
            }
        }
#else
        for(int k=0;k<2;k++)for(int mode=0;mode<4;mode++){
            double logw;
            if(mode==0)logw=-.18*err[k]-.07*err[1-k]-.8*chg[k]-.35*chg[1-k];
            if(mode==1)logw=-.7*err[k]-.15*err[1-k]-2*chg[k]-.65*chg[1-k];
            if(mode==2)logw=-.75*(err[0]+err[1])-1.8*(chg[0]+chg[1]);
            if(mode==3)logw=-2.2*err[k]-2*chg[k]-.06*err[1-k];
            int index=k*20+mode*5;
            if(logw>top[k][mode]){float f=(float)exp(top[k][mode]-logw);totals[k][mode]*=f;for(int a=0;a<8;a++)for(int s=0;s<5;s++)out[a*stride+index+s]*=f;top[k][mode]=logw;}
            double weight=exp(logw-top[k][mode]);totals[k][mode]+=weight;
            for(int a=0;a<8;a++){
                int v=pos+w*dy[a]+dx[a];if(v<0||v>=n)continue;
                int delta=fields[k][v]-fields[k][pos],other=fields[1-k][v]-fields[1-k][pos];float* row=out+a*stride+index;
                row[0]+=(float)(weight*(delta<0));row[1]+=(float)(weight*(delta==0));row[2]+=(float)(weight*(delta<0&&other<0));row[3]+=(float)(weight*(delta<0&&other<=0));row[4]+=(float)(weight*(world%2));
            }
        }
#endif
    }
#ifdef MISSION
    for(int a=0;a<8;a++)for(int m=0;m<2;m++)for(int i=0;i<20;i++)out[a*stride+20*m+i]/=(float)mission_total[m];
#else
    for(int a=0;a<8;a++)for(int k=0;k<2;k++)for(int mode=0;mode<4;mode++){
        float *row=out+a*stride+k*20+mode*5;for(int s=0;s<5;s++)row[s]/=(float)totals[k][mode];
        if(mode==1){out[a*stride+40+2*k]=(float)(top[k][mode]/12.);out[a*stride+41+2*k]=(float)(totals[k][mode]/draws);}
    }
#endif
}
