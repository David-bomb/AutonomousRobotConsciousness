// Plan terminal resource routes on visible roads and coherent possible completions.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <numeric>
#include <queue>
#include <string>
#include <vector>
using namespace std;
namespace {
constexpr int INF=16000,MAX=200,FEATURES=24;
using D=vector<int>; using Edges=vector<array<int,8>>;
uint32_t mix(uint32_t x){x^=x>>16;x*=0x7feb352d;x^=x>>15;x*=0x846ca68b;return x^(x>>16);}
struct DSU{
    D parent;
    explicit DSU(int n):parent(n,-1){}
    int root(int a){return parent[a]<0?a:parent[a]=root(parent[a]);}
    bool join(int a,int b){a=root(a);b=root(b);if(a==b)return false;
        if(parent[a]>parent[b])swap(a,b);parent[a]+=parent[b];parent[b]=a;return true;}
};
Edges edges(const string& mask,int w,int h){
    Edges next(w*h);for(auto &r:next)r.fill(-1);
    const int step[]={-w,1,w,-1,1-w,1+w,w-1,-1-w};
    for(int y=1;y<h-1;y++)for(int x=1;x<w-1;x++){
        int p=x+y*w;if(mask[p]!='.')continue;
        for(int i=0;i<4;i++)if(mask[p+step[i]]=='.')next[p][i]=p+step[i];
        for(int i=0;i<4;i++)if(next[p][i]>=0&&next[p][(i+1)%4]>=0&&mask[p+step[4+i]]=='.')next[p][4+i]=p+step[4+i];}
    return next;
}
D bfs(const Edges& edge,int start){
    D d(edge.size(),INF),q{start};d[start]=0;
    for(size_t i=0;i<q.size();i++)for(int n:edge[q[i]])if(n>=0&&d[n]==INF){d[n]=d[q[i]]+1;q.push_back(n);}
    return d;
}
string completion(const string&m,int w,int h,int goal,int sample){
    string out=m;
    for(char &c:out)c=(c=='#'||c=='?')?'#':'.';
    if(sample==-1)return out;
    // The optimistic bound allows every hidden interior cell. Other samples connect
    // the generator's odd lattice using stable random priorities and observed doors.
    if(sample==-2){for(int y=1;y<h-1;y++)for(int x=1;x<w-1;x++)if(m[x+w*y]=='?')out[x+w*y]='.';return out;}
    DSU set(w*h);vector<pair<uint32_t,int>> doors;int visible_doors=0,seen_even=0,open_even=0,cycles=0;
    for(int y=1;y<h-1;y++)for(int x=1;x<w-1;x++){
        int p=x+y*w;
        if((x&1)&&(y&1)){if(m[p]!='#')out[p]='.';continue;}
        if((x&1)==(y&1)){if(m[p]!='?'){seen_even++;open_even+=out[p]=='.';}continue;}
        int step=x&1?w:1;
        if(out[p]=='.'){visible_doors++;cycles+=!set.join(p-step,p+step);}
        else if(m[p]=='?')doors.emplace_back(mix(uint32_t(p)*83173u+(sample+1)*240911u),p);
    }
    sort(doors.begin(),doors.end());
    double loop_probability=min(.6,(cycles+1.)/(visible_doors+10.)*2.5);
    if(sample%5==0)loop_probability=max(.16,loop_probability);
    if(sample%5==1)loop_probability=0;
    for(auto [score,p]:doors){
        int step=(p%w)&1?w:1;bool bridge=set.join(p-step,p+step);
        if(bridge||mix(score+719u)<loop_probability*4294967295.)out[p]='.';
    }
    double rooms=(open_even+.1)/(seen_even+3.);
    for(int y=2;y<h-1;y+=2)for(int x=2;x<w-1;x+=2){
        int p=x+y*w;if(m[p]=='?'&&mix(p*379u+sample*71563u)<rooms*4294967295.)out[p]='.';
    }
    out[goal]='.';return out;
}
struct World{
    array<D,5> d;
    array<array<int,MAX>,4> tail;
    array<int,5> site;
    World(const string&m,int w,int h,const array<int,5>& targets,int sample):site(targets){
        auto g=edges(completion(m,w,h,site[4],sample),w,h);
        for(int i=0;i<5;i++)d[i]=bfs(g,site[i]);
        // After F, free stock is the remaining health budget; after R it is fuel.
        // The reverse shortest-path graph handles revisits, alternating services,
        // and a direct final leg from any contacted station.
        vector<vector<pair<int,int>>> rev(4*MAX);using Item=pair<int,int>;
        priority_queue<Item,vector<Item>,greater<Item>> q;
        for(auto &a:tail)a.fill(INF);
        for(int i=0;i<4;i++){
            int bound=i<2?199:100;
            for(int rem=1;rem<=bound;rem++){
                int f=i<2?100:rem,hp=i<2?rem:199;
                int end=d[4][site[i]];if(end<=min(f,hp)){tail[i][rem]=end;q.push({end,i*MAX+rem});}
                for(int j=0;j<4;j++){
                    if(i==j)continue;int n=d[j][site[i]];if(n>min(f,hp))continue;
                    int next=(j<2?hp:f)-n;
                    if(next>0)rev[j*MAX+next].push_back({i*MAX+rem,n});
                }
            }
        }
        while(!q.empty()){
            auto [value,s]=q.top();q.pop();if(value!=tail[s/MAX][s%MAX])continue;
            for(auto [prev,n]:rev[s])if(value+n<tail[prev/MAX][prev%MAX]){
                tail[prev/MAX][prev%MAX]=value+n;q.push({value+n,prev});}
        }
    }
    int value(int pos,int f,int h,int& first) const{
        first=4;int best=d[4][pos]<=min(f,h)?d[4][pos]:INF;
        for(int j=0;j<4;j++){
            int n=d[j][pos];if(n>min(f,h))continue;int rem=(j<2?h:f)-n;
            if(rem>0&&n+tail[j][rem]<best){best=n+tail[j][rem];first=j;}
        }
        return best;
    }
};
struct Posterior{
    string memory;int width,height;array<int,5> site;Edges real;vector<World> worlds;
    Posterior(const char*m,int w,int h,int goal,int samples):memory(m),width(w),height(h){
        int nf=0,nr=2;for(int i=0;i<w*h;i++){if(m[i]=='F')site[nf++]=i;if(m[i]=='R')site[nr++]=i;}site[4]=goal;
        real=edges(completion(memory,w,h,goal,-1),w,h);
        for(int i=-2;i<samples;i++)worlds.emplace_back(memory,w,h,site,i);
    }
};
}
extern "C" __declspec(dllexport) int route_features(const char*memory,int w,int h,int p,int goal,int old,
                                        int f,int health,int df,int dr,int pf,int pr,int samples,double *out,double *info){
    thread_local unique_ptr<Posterior>b;
    if(!b||b->memory!=memory||b->site[4]!=goal||b->width!=w||int(b->worlds.size())!=samples+2)
        b=make_unique<Posterior>(memory,w,h,goal,samples);
    int hp=2*health-1;fill(out,out+8*FEATURES,0.);fill(info,info+12,0.);
    const auto& actual=b->worlds[1];const auto& possible=b->worlds[0];int low=INF,hi=INF;
    for(int j=0;j<2;j++)low=min(low,actual.d[j][p]);
    for(int j=2;j<4;j++)hi=min(hi,actual.d[j][p]);
    info[0]=low;info[1]=hi;info[2]=actual.d[4][p];info[3]=possible.d[4][p];
    double total=0.,possible_weight=0.;int mask=0;array<double,8> minloss{};minloss.fill(100.);
    for(int a=0;a<8;a++)if(b->real[p][a]>=0)mask|=1<<a;
    for(int k=0;k<int(b->worlds.size());k++){
        const auto& sc=b->worlds[k];int fd=min(sc.d[0][p],sc.d[1][p]),rd=min(sc.d[2][p],sc.d[3][p]);
        int err=abs(fd-df)+abs(rd-dr),delta=0;
        if(old>=0&&pf>=0&&pr>=0)delta=abs((min(sc.d[0][old],sc.d[1][old])-fd)-(pf-df))+
                                               abs((min(sc.d[2][old],sc.d[3][old])-rd)-(pr-dr));
        double wt=(k==0?.28:k==1?.65:1.)*exp(-min(35.,.43*err+1.15*delta));
        array<int,8> value{},first{};value.fill(INF);int best=INF;
        for(int a=0;a<8;a++){
            int q=b->real[p][a];if(q<0)continue;
            int nF=q==b->site[0]||q==b->site[1]?100:f-1;
            int nH=q==b->site[2]||q==b->site[3]?199:hp-1;
            value[a]=q==goal?0:sc.value(q,nF,nH,first[a]);
            best=min(best,value[a]);
        }
        total+=wt;possible_weight+=wt*(best<INF);info[5]+=wt*(err==0&&delta==0);
        for(int a=0;a<8;a++){
            int q=b->real[p][a];if(q<0)continue;double* x=out+a*FEATURES;
            int gf=fd-min(sc.d[0][q],sc.d[1][q]),gr=rd-min(sc.d[2][q],sc.d[3][q]),gb=sc.d[4][p]-sc.d[4][q];
            x[0]+=wt*(value[a]<INF);x[1]+=wt*(best<INF&&value[a]==best);
            x[2]+=wt*(best<INF?min(12,value[a]-best):0);
            x[3]+=wt*(best<INF&&value[a]<=best+2);
            x[4]+=wt*(gf==1);x[5]+=wt*(gr==1);x[6]+=wt*(gb==1);
            if(best<INF&&value[a]==best)x[7+first[a]]+=wt;
            x[12]+=wt*(sc.d[4][q]<=min(f,hp)-1);
            x[13]+=wt/(1+min(200,sc.d[4][q]))*20.;
            if(k==0){x[14]=possible.d[4][p]-possible.d[4][q];x[15]=double(value[a]<INF);x[16]=min(30,value[a]-best);}
            if(k==1){
                x[17]=(low==df&&min(sc.d[0][q],sc.d[1][q])<low)||(q==old&&pf==df-1);
                x[18]=(hi==dr&&min(sc.d[2][q],sc.d[3][q])<hi)||(q==old&&pr==dr-1);
                x[19]=(sc.d[4][q]<sc.d[4][p]);
                x[20]=min(200,min(sc.d[0][q],sc.d[1][q]));
                x[21]=min(200,min(sc.d[2][q],sc.d[3][q]));
            }
            x[22]=possible.d[4][q]<=min(f,hp)-1; x[23]=int(old==q);
        }
    }
    for(int a=0;a<8;a++)for(int i=0;i<14;i++)out[a*FEATURES+i]/=max(total,1e-15);
    info[4]=possible_weight/max(total,1e-15);info[5]/=max(total,1e-15);info[6]=total;
    return mask;
}
