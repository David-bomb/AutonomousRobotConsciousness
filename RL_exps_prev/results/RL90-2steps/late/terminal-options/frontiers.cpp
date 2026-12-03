// In a tree a simple path leaving a connected observed road cannot re-enter it.
// Score unseen-side entries under this explicit hypothesis and a mixed room prior.
#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <queue>
#include <string>
#include <vector>
using namespace std;
namespace {
constexpr int INF=16000;
using V=vector<int>;using E=vector<array<int,8>>;
E graph(const string&m,int w,int h){
    E edges(w*h);for(auto&e:edges)e.fill(-1);int ds[]={-w,1,w,-1,1-w,1+w,w-1,-1-w};
    for(int y=1;y<h-1;y++)for(int x=1;x<w-1;x++){
        int p=x+y*w;if(m[p]!='.')continue;
        for(int a=0;a<4;a++)if(m[p+ds[a]]=='.')edges[p][a]=p+ds[a];
        for(int a=0;a<4;a++)if(edges[p][a]>=0&&edges[p][(a+1)%4]>=0&&m[p+ds[a+4]]=='.')edges[p][a+4]=p+ds[a+4];
    }
    return edges;
}
V unweighted(const E&e,int start,V* mask=nullptr){
    V d(e.size(),INF),q{start};d[start]=0;if(mask)mask->assign(e.size(),0);
    for(size_t i=0;i<q.size();i++){int p=q[i];
        for(int a=0;a<8;a++){int n=e[p][a];if(n<0)continue;
            int bit=mask?(p==start?1<<a:(*mask)[p]):0;
            if(d[n]>d[p]+1){d[n]=d[p]+1;q.push_back(n);if(mask)(*mask)[n]=bit;}
            else if(mask&&d[n]==d[p]+1)(*mask)[n]|=bit;}}
    return d;
}
struct Rim{int p,q;};
struct Board{
    string map;int w,h,goal;E known,latent;V in;vector<Rim>front;array<V,5> ds,undisclosed;array<int,5>sites{};
    Board(const char*m,int W,int H,int p,int g):map(m),w(W),h(H),goal(g){
        string k=map,l=map;int filled=0,observed=0,nf=0,nr=2;
        for(int i=0;i<w*h;i++){if(m[i]=='F')sites[nf++]=i;if(m[i]=='R')sites[nr++]=i;
            if((i%w)%2==0&&(i/w)%2==0&&m[i]!='?'){observed++;filled+=m[i]!='#';}
            k[i]=m[i]=='#'||m[i]=='?'?'#':'.';}
        sites[4]=g;known=graph(k,w,h);auto reached=unweighted(known,p);in.resize(w*h);
        for(int i=0;i<w*h;i++){
            in[i]=reached[i]<INF;
            l[i]=m[i]=='#'?'#':'.';
            if(m[i]=='?'&&(i%w)%2==0&&(i/w)%2==0&&filled==0)l[i]='#';
        }
        l[g]='.';latent=graph(l,w,h);
        for(int i=0;i<w*h;i++)if(in[i])for(int q:latent[i])if(q>=0&&!in[q])front.push_back({i,q});
        for(int s=0;s<5;s++){
            ds[s].assign(w*h,INF);undisclosed[s].assign(w*h,INF);int at=sites[s];ds[s][at]=0;undisclosed[s][at]=0;
            if(in[at])continue;
            using Item=pair<int,int>;priority_queue<Item,vector<Item>,greater<Item>> pq;pq.push({0,at});
            while(!pq.empty()){
                auto [d,cur]=pq.top();pq.pop();if(d!=undisclosed[s][cur])continue;
                for(int q:latent[cur])if(q>=0&&!in[q]){
                    int cost=(map[cur]=='?'||map[q]=='?')?3:1;
                    if(d+cost<undisclosed[s][q]){undisclosed[s][q]=d+cost;pq.push({d+cost,q});}
                }
            }
            V q{at};for(size_t j=0;j<q.size();j++){int u=q[j];for(int n:latent[u])if(n>=0&&!in[n]&&ds[s][n]>ds[s][u]+1){
                ds[s][n]=ds[s][u]+1;q.push_back(n);}}
        }
    }
};
struct Stat{int closest=INF,weighted=INF,walk=INF;double mass=0,within=0;};
}
extern "C" __declspec(dllexport) void frontier(const char*m,int w,int h,int p,int goal,int fuel,int health,
                                                int df,int dr,double*out){
    thread_local unique_ptr<Board>b;
    if(!b||b->map!=m||b->goal!=goal||!b->in[p])b=make_unique<Board>(m,w,h,p,goal);
    V mask;auto d=unweighted(b->known,p,&mask);array<array<Stat,3>,8> all{};int budget=min(fuel,health*2);
    auto add=[&](int target,int bits,int total,int weighted,int walk){
        if(!bits||total>=INF)return;int k=target==4?0:target<2?1:2;
        int cap=k==0?budget:k==1?df:dr;
        for(int a=0;a<8;a++)if(bits&(1<<a)){
            auto&z=all[a][k];z.closest=min(z.closest,total);z.weighted=min(z.weighted,weighted);z.walk=min(z.walk,walk);
            z.mass+=exp(-.095*total-.022*max(0,weighted-total));
            if(total<=cap)z.within+=exp(-.075*total-.035*walk);
        }
    };
    for(int s=0;s<5;s++){
        int site=b->sites[s];
        if(b->in[site])add(s,mask[site],d[site],d[site],0);
        else for(auto fr:b->front){
            if(b->ds[s][fr.q]>=INF)continue;
            int bits=mask[fr.p];if(fr.p==p){
                for(int a=0;a<8;a++)if(b->latent[p][a]==fr.q)bits|=1<<a;
            }
            add(s,bits,d[fr.p]+1+b->ds[s][fr.q],d[fr.p]+1+b->undisclosed[s][fr.q],d[fr.p]);
        }
    }
    for(int k=0;k<3;k++){
        int mind=INF,minw=INF;double maxm=1e-15,maxcap=1e-15;
        for(int a=0;a<8;a++)if(b->known[p][a]>=0){auto&z=all[a][k];mind=min(mind,z.closest);minw=min(minw,z.weighted);
            maxm=max(maxm,z.mass);maxcap=max(maxcap,z.within);}
        for(int a=0;a<8;a++){auto&z=all[a][k];double*q=out+a*24+k*8;int cap=k==0?budget:k==1?df:dr;
            q[0]=z.closest<INF&&z.closest==mind;q[1]=z.weighted<INF&&z.weighted==minw;
            q[2]=z.closest<=cap;q[3]=min(40,max(0,z.closest-mind))/40.;
            q[4]=min(40,max(0,z.weighted-minw))/40.;q[5]=z.mass/maxm;q[6]=z.within/maxcap;
            q[7]=max(-1.,min(1.,(cap-z.closest)/20.));
        }
    }
}
