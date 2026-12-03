#include "../E-0020/posterior/worlds.cpp"

namespace {
constexpr int NO=-1, MAYBE=0, EXISTS=1, WITNESS=2;
struct Request{int start,ban,kind,goal;};

// Returns the length and the unknown support of one shortest path. Traversable
// side cells are required by each diagonal even if they are banned as vertices.
int shortest(const Snapshot& g,const Bits& road,const Request& q,Vec& support){
    Vec parent(g.n,-1),action(g.n,-1),dist(g.n,0),queue{q.start};
    Bits terminal(g.n,0);for(int z:g.sites[q.kind])terminal[z]=1;
    parent[q.start]=q.start;
    for(size_t j=0;j<queue.size();++j){
        int p=queue[j];
        if(terminal[p]){
            support.clear();
            for(int z=p;z!=q.start;z=parent[z]){
                if(g.memory[z]=='?')support.push_back(z);
                int a=action[z],v=parent[z];
                if(a>=4)for(int side:{v+dx[a],v+g.s*dy[a]})
                    if(g.memory[side]=='?')support.push_back(side);
            }
            std::sort(support.begin(),support.end());
            support.erase(std::unique(support.begin(),support.end()),support.end());
            return dist[p];
        }
        for(int a=0;a<8;++a){
            int z=p+g.delta[a];
            if(z==q.ban||parent[z]>=0||!g.edge(road,p,a))continue;
            parent[z]=p;action[z]=a;dist[z]=dist[p]+1;queue.push_back(z);
        }
    }
    support.clear();return inf;
}

int solve(const Snapshot& g,Bits& road,const std::array<Request,3>& queries,int& budget){
    if(budget==0)return MAYBE;
    --budget;Vec cut,support;bool violated=false;
    for(auto& q:queries){
        int d=shortest(g,road,q,support);
        if(d>q.goal)return NO;
        if(d<q.goal){
            if(support.empty())return NO;
            if(!violated||support.size()<cut.size())cut=support;
            violated=true;
        }
    }
    if(!violated)return EXISTS;
    bool unresolved=false;
    for(int z:cut){
        if(!budget)return MAYBE;
        road[z]=0;int result=solve(g,road,queries,budget);road[z]=1;
        if(result==EXISTS)return EXISTS;
        unresolved|=result==MAYBE;
    }
    return unresolved?MAYBE:NO;
}
int advance(int d){return d>=inf?inf:1+d;}
}

// Per legal (action,type): optimistic length, visible length, status, search nodes.
// Address-specific rows have length two (optimistic and visible). Last output
// counts stations per type possibly nearest, from the optimistic graph.
extern "C" __declspec(dllexport) void certificate(const char* m,int w,int h,int x,int y,int bx,int by,
                 int tx,int ty,int f,int r,int* out,int* address,int* possible){
    Snapshot g(m,w,h,x,y,bx,by,f,r);
    Bits known(g.n,0);for(int q:g.known)known[q]=g.possible[q];
    Vec from;g.wave(g.possible,{g.p},-1,from);
    for(int k=1;k<=2;++k)for(int s:g.sites[k])possible[k-1]+=from[s]<=g.measured[k];
    Vec lo,hi;
    for(int k=0;k<=2;++k){
        Vec endpoints=k?g.sites[k]:Vec{g.id(tx,ty)};
        g.wave(g.possible,endpoints,g.p,lo);g.wave(known,endpoints,g.p,hi);
        for(int a=0;a<8;++a){
            int n=g.p+g.delta[a];
            bool legal=g.edge(known,g.p,a);
            int l=legal?advance(lo[n]):inf,u=legal?advance(hi[n]):inf;
            if(!k){address[2*a]=l;address[2*a+1]=u;continue;}
            int* v=out+(a*2+k-1)*4;
            int d=g.measured[k];v[0]=l;v[1]=u;
            if(!legal||d<=0){v[2]=MAYBE;continue;}
            if(l>d){v[2]=NO;continue;}
            if(u==d){v[2]=WITNESS;continue;}
            int budget=16;
            std::array<Request,3> qs{{{g.p,-1,1,f<0?inf:f},{g.p,-1,2,r<0?inf:r},{n,g.p,k,d-1}}};
            Bits road=g.possible;
            v[2]=solve(g,road,qs,budget);v[3]=16-budget;
        }
    }
}
