// Enumerate the first uncertain edge of each potentially shortest service route.
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>
#include <cmath>
namespace {
constexpr int W=41,N=W*W,INF=12000;
constexpr int dx[]={0,1,0,-1,1,1,-1,-1},dy[]={-1,0,1,0,-1,1,1,-1};
struct Graph {
    std::array<std::array<int,8>,N> edges;
    Graph(const uint8_t* map,int w,int h,bool optimistic) {
        for(auto& row:edges)row.fill(-1);
        auto open=[&](int x,int y){
            if(x<=0||y<=0||x>=w-1||y>=h-1)return false;
            int c=map[y*W+x];return c!=1&&c!=6&&(c!=0||optimistic);
        };
        for(int y=1;y<h-1;y++)for(int x=1;x<w-1;x++)if(open(x,y))
            for(int a=0;a<8;a++) {
                int X=x+dx[a],Y=y+dy[a];
                if(open(X,Y)&&open(X,y)&&open(x,Y))edges[y*W+x][a]=Y*W+X;
            }
    }
    std::array<int,N> dist(int src,std::array<int,N>* first=nullptr) const {
        std::array<int,N>d,queue; d.fill(INF);
        int head=0,tail=0;d[src]=0;queue[tail++]=src;
        if(first)first->fill(0);
        while(head<tail){
            int u=queue[head++];
            for(int a=0;a<8;a++) {
                int v=edges[u][a];if(v<0||d[v]<d[u]+1)continue;
                if(d[v]==INF){d[v]=d[u]+1;queue[tail++]=v;}
                if(first)(*first)[v]|=(u==src?1<<a:(*first)[u]);
            }
        }
        return d;
    }
};
}
extern "C" __declspec(dllexport) int passages(const uint8_t* map,const int16_t* state,int cap,int16_t* meta,float* data){
    int w=0,h=0;while(w<W&&map[w]!=6)++w;while(h<W&&map[h*W]!=6)++h;
    if(w<3||h<3)return -1;
    int p=state[1]*W+state[0],old=p-state[2]-W*state[3];
    Graph known(map,w,h,false),maybe(map,w,h,true);
    std::array<int,N> first;
    auto from=known.dist(p,&first),past=known.dist(old);
    std::vector<int> sites[2];
    for(int u=0;u<N;u++)if(map[u]==3||map[u]==4)sites[map[u]-3].push_back(u);
    if(sites[0].size()!=2||sites[1].size()!=2)return -2;
    int rows=0;
    for(int k=0;k<2;k++){
        int reading=state[4+k],earlier=state[8+k]==-2?-1:reading+state[8+k];
        if(reading<=0)continue;
        auto d0=maybe.dist(sites[k][0]),d1=maybe.dist(sites[k][1]);
        int other=1-k;
        for(int u=0;u<N;u++){
            int l=from[u];if(l>=INF||l>reading)continue;
            bool complete=map[u]==3+k&&l==reading;
            for(int a=0;a<(complete?1:8);a++){
                int v=complete?u:maybe.edges[u][a];
                int depth=l+(complete?0:1),left=reading-depth;
                if(v<0||left<0||(!complete&&(known.edges[u][a]>=0||from[v]<depth)))continue;
                if(std::min(d0[v],d1[v])>left||past[v]+left<earlier||past[u]+reading-l<earlier)continue;
                int mask=l==0?1<<a:first[u];
                if(!mask)continue;
                if(rows>=cap)return -3;
                auto m=meta+6*rows; m[0]=k;m[1]=u;m[2]=v;m[3]=depth;m[4]=mask;m[5]=complete;
                float* z=data+46*rows++;int j=0;
                auto add=[&](float f){z[j++]=f;};
                int vx=v%W,vy=v/W;
                add(complete);add(k);add(l/30.f);add(left/40.f);add(reading/40.f);
                add(state[4+other]/40.f);add((earlier<0?2:earlier-reading));
                add(state[8+other]);add(state[6]/80.f);add(state[7]/65.f);
                add(std::min(d0[v],d1[v])/40.f);add(std::min(80,std::max(d0[v],d1[v]))/60.f);
                add(std::min(80,past[u])/45.f);add(std::min(80,past[v])/45.f);
                add(vx%2);add(vy%2);add(dx[a]*dy[a]!=0);
                // Reflect into a frame aligned to the nearer hypothetical target.
                int ref=sites[k][d1[v]<d0[v]];
                int ux=ref%W-vx,uy=ref/W-vy;
                bool swap=std::abs(ux)<std::abs(uy);
                int sx=(swap?uy:ux)>=0?1:-1,sy=(swap?ux:uy)>=0?1:-1;
                auto vect=[&](int x,int y,float scale){
                    add((swap?y:x)*sx/scale);add((swap?x:y)*sy/scale);
                };
                vect(ux,uy,30);int second=sites[k][d1[v]>=d0[v]];
                vect(second%W-vx,second/W-vy,30);
                vect(vx-state[0],vy-state[1],30);
                vect(dx[a],dy[a],1);vect(state[2],state[3],1);
                for(int i=-1;i<=1;i++)for(int b=-1;b<=1;b++)if(i||b){
                    int rx=b*sx,ry=i*sy;if(swap)std::swap(rx,ry);
                    int code=map[v+rx+W*ry];add(code==0);add(code==1);
                }
                add(std::min(vx,w-1-vx)/18.f);add(std::min(vy,h-1-vy)/18.f);
                add((w+h)/75.f);
                if(j!=46)return -4;
            }
        }
    }
    return rows;
}
