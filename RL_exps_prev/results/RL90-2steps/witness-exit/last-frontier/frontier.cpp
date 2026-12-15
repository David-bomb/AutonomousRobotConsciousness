#include <algorithm>
#include <array>
#include <queue>
#include <vector>
#include <string>
#include <limits>
using std::array;using std::vector;
constexpr int inf=10000;
const int dx[8]={0,1,0,-1,1,1,-1,-1},dy[8]={-1,0,1,0,-1,1,1,-1};
using Graph=vector<array<int,8>>;
Graph lattice(const std::string& cells,int w,int h,bool optimistic){
    Graph g(w*h);
    auto open=[&](int x,int y){if(x<=0||x>=w-1||y<=0||y>=h-1)return false;
        const char c=cells[x+y*w];return c!='#'&&(optimistic||c!='?');};
    for(int p=0;p<w*h;p++){
        g[p].fill(-1);int x=p%w,y=p/w;if(!open(x,y))continue;
        for(int a=0;a<8;a++)if(open(x+dx[a],y+dy[a])&&(!dx[a]||!dy[a]||(open(x+dx[a],y)&&open(x,y+dy[a]))))
            g[p][a]=p+dx[a]+w*dy[a];
    }
    return g;
}
struct Wave{vector<int> d,parent,first;};
Wave wave(const Graph& g,int start,const vector<int>* forbidden=nullptr){
    const int n=int(g.size());Wave r{vector<int>(n,inf),vector<int>(n,-1),vector<int>(n,-1)};
    if(forbidden&&(*forbidden)[start]!=inf)return r;
    std::queue<int> q;r.d[start]=0;q.push(start);
    while(!q.empty()){
        int p=q.front();q.pop();
        for(int a=0;a<8;a++){
            int v=g[p][a];if(v<0||r.d[v]!=inf||(forbidden&&(*forbidden)[v]!=inf))continue;
            r.d[v]=r.d[p]+1;r.parent[v]=p;r.first[v]=p==start?a:r.first[p];q.push(v);
        }
    }
    return r;
}
struct Probe{int reach=1,back=1;};
Probe probe(const std::string& c,const Wave& from,int u,int start,int fuel,int hp){
    vector<int> path;for(int q=u;q!=start;q=from.parent[q])path.push_back(q);
    Probe out;
    for(int phase=0;phase<2;phase++){
        int f=fuel,h=hp,ph=phase;
        auto visit=[&](int q){--f;h-=ph;ph=1-ph;if(c[q]=='F')f=100;if(c[q]=='R')h=100;return f>0&&h>0;};
        for(auto it=path.rbegin();it!=path.rend();++it)if(!visit(*it)){out.reach=out.back=0;break;}
        if(out.reach)for(int q:path)if(!visit(from.parent[q])){out.back=0;break;}
    }
    return out;
}
// Row = u,v,direction,distance-to-u,outside-suffix, minimum-excess, allowed-second mask,
// first canonical command to u, unknown-diagonal-clearances, unknown-destination, route alive, roundtrip alive.
extern "C" __declspec(dllexport) int frontier_eval(const char* mem,int w,int h,int p,int b,int fuel,int hp,int* meta,int* output,int cap,unsigned char* component,int* pairout){
    if(!mem||w<3||h<3||p<0||p>=w*h||b<0||b>=w*h||!meta||!output||!component||!pairout)return -1;
    const int n=w*h;std::string cells(mem,n);cells[b]='B';Graph known=lattice(cells,w,h,false);Wave here=wave(known,p);
    for(int i=0;i<n;i++)component[i]=here.d[i]!=inf;
    std::fill(meta,meta+12,0);std::fill(pairout,pairout+64,-1);
    meta[4]=std::count(component,component+n,1); // K
    if(here.d[b]!=inf){meta[0]=0;return 0;}
    vector<int> sites;for(int q=0;q<n;q++)if(cells[q]=='F'||cells[q]=='R')sites.push_back(q);
    if(sites.size()!=4)return -2;
    Graph opt=lattice(cells,w,h,true);Wave toB=wave(opt,b);
    vector<Wave> dw,dk;for(int s:sites){dw.push_back(wave(opt,s));dk.push_back(wave(known,s));}
    int limit[4]={-1,-1,-1,-1};
    for(int i=0;i<4;i++)for(int j=0;j<4;j++)if(cells[sites[i]]!=cells[sites[j]]){
        const int dij=dw[i].d[sites[j]],capB=std::min(93,99-std::max(4,dij));
        if(dij>43||dk[i].d[sites[j]]<4||toB.d[sites[j]]>capB)continue;
        int k=meta[1]++;pairout[4*k]=sites[i];pairout[4*k+1]=sites[j];pairout[4*k+2]=dij;pairout[4*k+3]=capB;
        limit[j]=std::max(limit[j],capB);
    }
    for(int j=0;j<4;j++){
        if(!component[sites[j]])meta[6]++;
        if(limit[j]>=0){meta[2]++;if(!component[sites[j]])meta[3]++;}
    }
    if(!meta[1]||meta[3]){meta[0]=meta[1]?1:3;return 0;}
    meta[0]=2;Wave outside=wave(opt,b,&here.d);int count=0;
    for(int u=0;u<n;u++)if(component[u]){
        bool measured=false;Probe viable;
        for(int a=0;a<8;a++){
            int v=opt[u][a];if(v<0||component[v]||outside.d[v]==inf)continue;
            if(count>=cap)return -3;
            if(!measured){viable=probe(cells,here,u,p,fuel,hp);measured=true;}
            int excess=inf,mask=0;
            for(int j=0;j<4;j++)if(limit[j]>=0){int e=dw[j].d[u]+1+outside.d[v]-limit[j];excess=std::min(excess,e);if(e<=0)mask|=1<<j;}
            int sides=0;if(a>=4)sides=(cells[u+dx[a]]=='?')+(cells[u+w*dy[a]]=='?');
            int* row=output+12*count++;
            int vals[12]={u,v,a,here.d[u],outside.d[v],excess,mask,here.first[u],sides,int(cells[v]=='?'),viable.reach,viable.back};
            std::copy(vals,vals+12,row);meta[7]+=mask!=0;meta[8]+=sides>0;meta[9]+=cells[v]!='?';meta[10]+=viable.reach;meta[11]+=viable.back;
        }
    }
    meta[5]=count;return count;
}
