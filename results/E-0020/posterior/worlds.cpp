// Conditional road completions. All locations, distances and storage belong to this input.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

namespace {
using Bits=std::vector<unsigned char>;
using Vec=std::vector<int>;
constexpr int inf=100000000;
const int dx[8]={0,1,0,-1,1,1,-1,-1}, dy[8]={-1,0,1,0,-1,1,1,-1};
struct RNG {
    uint32_t state;
    uint32_t next(){state^=state<<13;state^=state>>17;state^=state<<5;return state;}
    int pick(int n){return next()%n;}
    double real(){return (next()+0.5)/4294967296.;}
    template<class T> void shuffle(std::vector<T>& v){
        for(int i=int(v.size())-1;i>0;--i) std::swap(v[i],v[pick(i+1)]);
    }
};
struct DSU {
    Vec root;
    explicit DSU(int n):root(n){std::iota(root.begin(),root.end(),0);}
    int find(int x){while(root[x]!=x){root[x]=root[root[x]];x=root[x];}return x;}
    bool join(int x,int y){x=find(x);y=find(y);if(x==y)return false;root[x]=y;return true;}
};
struct Snapshot {
    int w,h,s,n,p,b;
    std::array<int,8> delta;
    std::array<int,3> measured;
    std::array<Vec,3> sites;
    std::vector<char> memory;
    Vec known,area;
    Bits possible;
    Snapshot(const char* m,int width,int height,int x,int y,int bx,int by,int f,int r)
        :w(width),h(height),s(w+2),n(s*(h+2)),p(id(x,y)),b(id(bx,by)),measured{0,f,r},
         memory(n,'#'),possible(n,0) {
        for(int a=0;a<8;++a)delta[a]=dx[a]+dy[a]*s;
        for(int j=0;j<h;++j)for(int i=0;i<w;++i){
            int q=id(i,j); char c=m[j*w+i];
            if(q==b && c=='?') c='B';
            memory[q]=c; area.push_back(q); possible[q]=c!='#';
            if(c!='?')known.push_back(q);
            if(c=='F'||c=='R')sites[c=='R'?2:1].push_back(q);
        }
        sites[0].push_back(b);
    }
    int id(int x,int y)const{return (y+1)*s+x+1;}
    int at(int u,int v,int axis)const{return axis?id(v,u):id(u,v);}
    bool edge(const Bits& road,int q,int a)const{
        return road[q+delta[a]] && (a<4 || (road[q+dx[a]] && road[q+dy[a]*s]));
    }
    void constrain(Bits& road)const{for(int q:known)road[q]=possible[q];}
    // Breadth-first layers carry all shortest first directions. Removing a vertex from
    // the BFS leaves its road type intact for diagonal corner checks.
    void wave(const Bits& road,const Vec& starts,int ban,Vec& d,Bits* first=nullptr)const{
        d.assign(n,inf);
        if(first)first->assign(n,0);
        Vec queue; queue.reserve(n);
        for(int q:starts)if(q!=ban){queue.push_back(q);d[q]=0;}
        for(size_t i=0;i<queue.size();++i){
            int q=queue[i],nd=d[q]+1;
            for(int a=0;a<8;++a){
                int z=q+delta[a];
                if(z==ban||d[z]<nd||!edge(road,q,a))continue;
                if(d[z]==inf){d[z]=nd;queue.push_back(z);}
                if(first)(*first)[z]|=(q==p?(1<<a):(*first)[q]);
            }
        }
    }
    double disagreement(const Bits& road)const{
        int misses=0;
        for(int q:known)misses+=road[q]!=possible[q];
        return double(misses)/std::max(size_t(1),known.size());
    }
};

struct GridFit { int ox=0,oy=0,errors=inf,evidence=0; };
GridFit lattice_fit(const Snapshot& g){
    GridFit best;
    for(int oy=0;oy<2;++oy)for(int ox=0;ox<2;++ox){
        int errors=0,evidence=0;
        for(int q:g.known){
            int x=q%g.s-1,y=q/g.s-1;
            bool cx=(x%2==ox),cy=(y%2==oy);
            if(cx!=cy)continue;
            if(cx && (x==0||x==g.w-1||y==0||y==g.h-1) && !g.possible[q])continue;
            ++evidence;errors+=(bool(g.possible[q])!=cx);
        }
        if(errors<best.errors || (errors==best.errors && evidence>best.evidence))
            best={ox,oy,errors,evidence};
    }
    return best;
}

Bits lattice(const Snapshot& g,const GridFit& fit,RNG& rng,bool depth){
    Bits road(g.n,0); DSU components(g.n);
    std::vector<std::array<int,3>> edges;
    for(int y=fit.oy;y<g.h;y+=2)for(int x=fit.ox;x<g.w;x+=2){
        int q=g.id(x,y);
        if(!g.possible[q])continue;
        road[q]=1;
        for(int z:{x+2<g.w?q+2:-1,y+2<g.h?q+2*g.s:-1}){
            if(z<0||!g.possible[z])continue;
            int door=(q+z)/2;
            if(!g.possible[door])continue;
            if(g.memory[door]!='?'){components.join(q,z);road[door]=1;}
            else edges.push_back({q,z,door});
        }
    }
    rng.shuffle(edges);
    if(depth){
        std::vector<std::vector<std::pair<int,int>>> adj(g.n);
        for(const auto& e:edges){
            int a=components.find(e[0]),b=components.find(e[1]);
            if(a!=b){adj[a].emplace_back(b,e[2]);adj[b].emplace_back(a,e[2]);}
        }
        Bits seen(g.n,0);
        for(const auto& e:edges){
            int root=components.find(e[0]);if(seen[root])continue;
            Vec stack{root};seen[root]=1;
            while(!stack.empty()){
                int u=stack.back();
                if(adj[u].empty()){stack.pop_back();continue;}
                auto v=adj[u].back();adj[u].pop_back();
                if(seen[v.first])continue;
                seen[v.first]=1;road[v.second]=1;stack.push_back(v.first);
            }
        }
    }else{
        for(const auto& e:edges)if(components.join(e[0],e[1]))road[e[2]]=1;
    }
    if(rng.pick(3)==0)for(int i=0;i<3 && !edges.empty();++i)road[edges[rng.pick(int(edges.size()))][2]]=1;
    return road;
}

Bits barriers(const Snapshot& g,int axis,RNG& rng){
    int w=axis?g.h:g.w,h=axis?g.w:g.h;
    Bits road(g.n,0), stripe(w,0);
    for(int q:g.area)road[q]=1;
    for(int x=1;x+1<w;++x){
        int walls=0,free=0;
        for(int y=1;y+1<h;++y){char c=g.memory[g.at(x,y,axis)];walls+=c=='#';free+=c!='?'&&c!='#';}
        if(walls>=1 && walls*2>=free)stripe[x]=1;
    }
    for(int x=2+rng.pick(3);x<w-1;x+=3+rng.pick(5)){
        bool near=false;
        for(int j=std::max(0,x-2);j<std::min(w,x+3);++j)near|=stripe[j]!=0;
        if(!near)stripe[x]=1;
    }
    for(int x=0;x<w;++x)if(stripe[x]){
        Vec gates;
        for(int y=0;y<h;++y){
            int q=g.at(x,y,axis);
            if(g.possible[q] && g.memory[q]!='?')gates.push_back(y);
            road[q]=0;
        }
        int added=gates.empty()?1+rng.pick(2):rng.pick(2);
        for(int i=0;i<added;++i)gates.push_back(rng.pick(h));
        for(int y:gates)for(int j=y;j<std::min(h,y+1+int((x+y)%3));++j)road[g.at(x,j,axis)]=1;
    }
    return road;
}

Bits terraces(const Snapshot& g,int axis,RNG& rng){
    int w=axis?g.h:g.w,h=axis?g.w:g.h;
    std::vector<double> score(h),best(h,-1e20);
    Vec prev(h,-1);
    for(int y=0;y<h;++y){
        int walls=0,free=0;
        for(int x=w/5;x<w-w/5;++x){
            char c=g.memory[g.at(x,y,axis)];
            walls+=c=='#';free+=c!='?' && c!='#';
        }
        score[y]=1.7*free-4.*walls+2.*rng.real()-1.;
        if(y<5)best[y]=score[y];
        for(int gap=2;gap<=5&&gap<=y;++gap){
            double v=best[y-gap]+score[y];
            if(v>best[y]){best[y]=v;prev[y]=y-gap;}
        }
    }
    int end=int(std::max_element(best.begin()+std::max(0,h-5),best.end())-best.begin());
    Vec bands;for(int y=end;y>=0;y=prev[y])bands.push_back(y);
    std::reverse(bands.begin(),bands.end());
    Bits road(g.n,0);
    int side=rng.pick(2),previous=-1,previous_y=-1;
    for(int y:bands){
        int left=rng.pick(1+w/5),right=w-1-rng.pick(1+w/5);
        for(int x=0;x<w;++x)if(g.memory[g.at(x,y,axis)]!='?'&&g.possible[g.at(x,y,axis)]){
            left=std::min(left,x);right=std::max(right,x);
        }
        if(previous>=0){
            for(int z=previous_y;z<=y;++z)road[g.at(previous,z,axis)]=1;
            for(int x=std::min(previous,side?left:right);x<=std::max(previous,side?left:right);++x)
                road[g.at(x,y,axis)]=1;
        }
        for(int x=left;x<=right;++x)road[g.at(x,y,axis)]=1;
        previous=side?right:left;previous_y=y;side=!side;
    }
    return road;
}

Bits rings(const Snapshot& g,RNG& rng){
    Bits road(g.n,0);
    auto score=[&](int l,int r,int t,int b){
        double result=0;
        auto evidence=[&](int q){return g.memory[q]=='?'?0:(g.possible[q]?1:-4);};
        for(int x=l;x<=r;++x)result+=evidence(g.id(x,t))+evidence(g.id(x,b));
        for(int y=t+1;y<b;++y)result+=evidence(g.id(l,y))+evidence(g.id(r,y));
        return result;
    };
    int inset=0;
    if(g.w>=4 && g.h>=4)
        inset=score(1,g.w-2,1,g.h-2)+2*rng.real()>score(0,g.w-1,0,g.h-1)+2*rng.real();
    int l=inset,r=g.w-1-inset,t=inset,b=g.h-1-inset;
    while(l<=r && t<=b){
        for(int x=l;x<=r;++x)road[g.id(x,t)]=road[g.id(x,b)]=1;
        for(int y=t;y<=b;++y)road[g.id(l,y)]=road[g.id(r,y)]=1;
        int nl=0,nr=0,nt=0,nb=0;double best=-1e30;
        for(int trial=0;trial<10;++trial){
            int ll=l+2+rng.pick(3),rr=r-2-rng.pick(3),tt=t+2+rng.pick(3),bb=b-2-rng.pick(3);
            if(ll>=rr||tt>=bb)continue;
            double quality=score(ll,rr,tt,bb)+2*rng.real();
            if(quality>best){best=quality;nl=ll;nr=rr;nt=tt;nb=bb;}
        }
        if(best< -1e20)break;
        int side=rng.pick(4);
        for(int j=0;j<2;++j){
            int a=(side+2*j)%4,x=nl+rng.pick(nr-nl+1),y=nt+rng.pick(nb-nt+1);
            if(a==0||a==2)for(int v=a==0?t:nb;v<=(a==0?nt:b);++v)road[g.id(x,v)]=1;
            else for(int u=a==1?nr:l;u<=(a==1?r:nl);++u)road[g.id(u,y)]=1;
        }
        l=nl;r=nr;t=nt;b=nb;
    }
    return road;
}

struct Draw {
    double log_weight=-1e30;
    std::array<int,3> ds{inf,inf,inf},bits{};
};
Draw describe(const Snapshot& g,Bits road,double prior){
    Draw out;
    double error=g.disagreement(road);
    g.constrain(road);
    Bits first;Vec d;g.wave(road,{g.p},-1,d,&first);
    double loss=0;
    for(int k=0;k<3;++k){
        for(int q:g.sites[k])out.ds[k]=std::min(out.ds[k],d[q]);
        if(out.ds[k]<inf)for(int q:g.sites[k])if(d[q]==out.ds[k])out.bits[k]|=first[q];
        if(!k || g.measured[k]<0)continue;
        if(out.ds[k]==inf)return out;
        loss+=std::log1p(std::abs(out.ds[k]-g.measured[k])/(1.0+.035*g.measured[k]));
    }
    if(out.ds[0]==inf)return out;
    // A disconnected marked road weakens this draw, even when the nearest station is reachable.
    int missing=0;for(int k=1;k<3;++k)for(int q:g.sites[k])missing+=(d[q]==inf);
    out.log_weight=prior-16.*error-2.7*loss-.8*missing;
    return out;
}
}

extern "C" __declspec(dllexport) void posterior_fields(const char* m,int w,int h,int x,int y,int bx,int by,
                                                      int f,int r,float* votes,float* banned,float* summary){
    Snapshot g(m,w,h,x,y,bx,by,f,r);
    for(int k=1;k<3;++k)if(g.measured[k]>0){
        Vec d;g.wave(g.possible,g.sites[k],g.p,d);
        for(int a=0;a<8;++a)banned[a*3+k]=float(d[g.p+g.delta[a]]>=g.measured[k]);
    }
    auto fit=lattice_fit(g);
    std::vector<Draw> draws;
    // An open completion remains a physically possible hypothesis with zero obstacle prior.
    Bits open=g.possible;
    draws.push_back(describe(g,open,-2.8));
    for(int i=0;i<31;++i){
        RNG rng{uint32_t(291891u+97531u*i)};
        Bits road;double prior=0;
        if(i<10){
            if(fit.errors||fit.evidence<3)continue;
            road=lattice(g,fit,rng,i%2==0);
            prior=std::min(3.,.06*fit.evidence)-std::log(10.);
        }else if(i<16){road=barriers(g,i%2,rng);prior=-2.2;}
        else if(i<22){road=terraces(g,i%2,rng);prior=-1.9;}
        else if(i<27){road=rings(g,rng);prior=-1.9;}
        else{
            road=g.possible;
            double closed=.08+.07*(i-27);
            for(int q:g.area)if(g.memory[q]=='?')road[q]=rng.real()>closed;
            prior=-2.3;
        }
        draws.push_back(describe(g,std::move(road),prior));
    }
    double top=-1e30;for(const auto& v:draws)top=std::max(top,v.log_weight);
    if(top < -1e20)return;
    double total=0,b_mean=0;
    for(const auto& v:draws){
        double wt=std::exp(v.log_weight-top); if(wt<1e-8)continue;
        total+=wt;b_mean+=wt*v.ds[0];
        for(int k=0;k<3;++k)for(int a=0;a<8;++a)
            if(v.bits[k]&(1<<a))votes[a*3+k]+=float(wt);
    }
    for(int i=0;i<24;++i)votes[i]/=float(total);
    summary[0]=float(b_mean/total);
    summary[1]=float(std::clamp(1.0+(top+4.)*.07,.3,1.0));
}
