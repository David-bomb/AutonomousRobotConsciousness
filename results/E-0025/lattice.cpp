// Counterfactual lattice completions depend only on a single typed observation.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

namespace {
using Bytes = std::vector<unsigned char>;
using Ints = std::vector<int>;
constexpr int unlimited = 100000;
struct Random {
    uint32_t s = 251025u;
    uint32_t next() { s ^= s<<13; s ^= s>>17; s ^= s<<5; return s; }
    int pick(int n) { return next()%n; }
    double uniform() { return (0.5+next())/4294967296.; }
    template<class T> void shuffle(std::vector<T>& v) {
        for(int i=int(v.size())-1; i>0; --i) std::swap(v[i],v[pick(i+1)]);
    }
};
struct Components {
    Ints parent;
    explicit Components(int n):parent(n){std::iota(parent.begin(),parent.end(),0);}
    int find(int a){while(parent[a]!=a){parent[a]=parent[parent[a]]; a=parent[a];} return a;}
    bool join(int a,int b){a=find(a);b=find(b);if(a==b)return false;parent[a]=b;return true;}
};
struct Link {int a,b,door;};
struct Grid {
    int w,h,s,n,p,b,target,kind;
    std::array<int,4> delta;
    std::array<int,3> sensor;
    Ints sites[3]; std::vector<char> memory;
    Grid(const char* m,int width,int height,int x,int y,int bx,int by,int tx,int ty,int f,int r):
       w(width),h(height),s(w+2),n(s*(h+2)),p(id(x,y)),b(id(bx,by)),target(id(tx,ty)),
       delta{-s,1,s,-1},sensor{-1,f,r},memory(n,'#'){
        for(int j=0;j<h;++j) for(int i=0;i<w;++i){
            int q=id(i,j); char c=m[j*w+i];
            memory[q]=(q==b && c=='?')?'B':c;
            if(c=='F'||c=='R') sites[c=='F'?1:2].push_back(q);
        }
        sites[0].push_back(b);
        kind=memory[target]=='F'?1:memory[target]=='R'?2:0;
    }
    int id(int x,int y)const{return (y+1)*s+x+1;}
};
struct Parity {int x=0,y=0,errors=unlimited,evidence=0;};
Parity fit(const Grid& g){
    Parity best;
    for(int py=0;py<2;py++)for(int px=0;px<2;px++){
        int errors=0,evidence=0;
        for(int y=0;y<g.h;y++)for(int x=0;x<g.w;x++){
            char c=g.memory[g.id(x,y)];
            if(c=='?')continue;
            bool ax=(x%2==px),ay=(y%2==py);
            if(ax!=ay)continue;
            if(ax && c=='#' && (x==0||x==g.w-1||y==0||y==g.h-1))continue;
            evidence++; errors+=(ax!=(c!='#'));
        }
        if(errors<best.errors || (errors==best.errors&&evidence>best.evidence))best={px,py,errors,evidence};
    }
    return best;
}
struct Lattice {
    Bytes nodes; std::vector<Link> compulsory,possible;
    Lattice(const Grid& g,const Parity& t,bool frame):nodes(g.n,0){
        for(int y=t.y;y<g.h;y+=2)for(int x=t.x;x<g.w;x+=2){
            int q=g.id(x,y);
            if(g.memory[q]=='#')continue;
            if(frame&&(x==0||x==g.w-1||y==0||y==g.h-1))continue;
            nodes[q]=1;
        }
        for(int y=t.y;y<g.h;y+=2)for(int x=t.x;x<g.w;x+=2){
            int q=g.id(x,y); if(!nodes[q])continue;
            for(int step:{1,g.s}){
                if((step==1&&x+2>=g.w)||(step!=1&&y+2>=g.h))continue;
                int door=q+step,z=q+2*step;
                if(!nodes[z]||g.memory[door]=='#')continue;
                (g.memory[door]=='?'?possible:compulsory).push_back({q,z,door});
            }
        }
    }
};
struct Field {
    Ints queue,dist,prev; Bytes first;
    explicit Field(int n):queue(n),dist(n),prev(n),first(n){}
    void wave(const Grid& g,const Bytes& roads,int start,int stop=-1){
        std::fill(dist.begin(),dist.end(),unlimited);
        int tail=0;
        if(!roads[start])return;
        queue[tail++]=start; dist[start]=0; first[start]=0;
        for(int i=0;i<tail;i++){
            int q=queue[i]; if(q==stop)return;
            for(int a=0;a<4;a++){
                int z=q+g.delta[a];if(!roads[z])continue;
                int nd=dist[q]+1;
                unsigned char f=q==start?1u<<a:first[q];
                if(nd==dist[z]){first[z]|=f;continue;}
                if(nd>dist[z])continue;
                dist[z]=nd;prev[z]=q;first[z]=f;queue[tail++]=z;
            }
        }
    }
};
struct Sample {double error=0; std::array<int,3> dirs{};};
Sample score(const Grid& g,const Bytes& roads,Field& field){
    field.wave(g,roads,g.p);
    Sample v; int nearest[3]{unlimited,unlimited,unlimited};int bits[3]{};
    for(int k=0;k<3;k++){
        for(int z:g.sites[k])if(field.dist[z]<unlimited){
            if(field.dist[z]<nearest[k]){nearest[k]=field.dist[z];bits[k]=field.first[z];}
            else if(field.dist[z]==nearest[k])bits[k]|=field.first[z];
        }
        if(k && g.sensor[k]>=0) v.error+=std::min(500,std::abs(nearest[k]-g.sensor[k]));
    }
    v.dirs={field.dist[g.target]<unlimited?field.first[g.target]:0,bits[g.kind],bits[0]};
    return v;
}
Bytes draw(const Grid& g,const Lattice& lat,Random& rng,bool depth){
    Bytes road=lat.nodes;Components comp(g.n);
    for(auto e:lat.compulsory){road[e.door]=1;comp.join(e.a,e.b);}
    auto links=lat.possible;rng.shuffle(links);
    if(depth){
        std::vector<std::vector<std::pair<int,int>>> adj(g.n);
        for(auto e:links){int a=comp.find(e.a),b=comp.find(e.b);
            if(a!=b){adj[a].push_back({b,e.door});adj[b].push_back({a,e.door});}}
        Bytes used(g.n,0);Ints stack;
        for(auto e:links){int i=comp.find(e.a);if(used[i])continue;stack.push_back(i);used[i]=1;
            while(!stack.empty()){int q=stack.back();
                if(adj[q].empty()){stack.pop_back();continue;}
                auto v=adj[q].back();adj[q].pop_back();if(used[v.first])continue;
                used[v.first]=1;road[v.second]=1;stack.push_back(v.first);}
        }
    }else for(auto e:links)if(comp.join(e.a,e.b))road[e.door]=1;
    return road;
}
bool change(const Grid& g,const Lattice& lat,Bytes& roads,Field& field,Random& rng,int& added,int& removed){
    if(lat.possible.empty())return false;
    for(int attempt=0;attempt<12;attempt++){
        auto e=lat.possible[rng.pick(int(lat.possible.size()))];
        if(roads[e.door])continue;
        field.wave(g,roads,e.a,e.b);
        if(field.dist[e.b]>=unlimited)continue;
        int n=0,candidate=-1,q=e.b;
        while(q!=e.a){
            int mid=field.prev[q];
            if(mid==e.a)break;
            if(g.memory[mid]=='?' && rng.pick(++n)==0)candidate=mid;
            q=field.prev[mid];
        }
        if(candidate<0)continue;
        roads[candidate]=0; roads[e.door]=1;added=e.door;removed=candidate;return true;
    }
    return false;
}
}
extern "C" __declspec(dllexport) void infer_lattice(const char* memory,int w,int h,int x,int y,
    int bx,int by,int tx,int ty,int f,int r,int optimize,float* meta,float* votes){
    Grid g(memory,w,h,x,y,bx,by,tx,ty,f,r);Parity t=fit(g);
    meta[0]=float(t.evidence);meta[1]=float(t.errors);
    if(t.errors || t.evidence<7 || (f<0&&r<0))return;
    bool border=false;
    for(int j=0;j<h;j++)for(int i=0;i<w;i++)if(i==0||j==0||i==w-1||j==h-1){
        char c=g.memory[g.id(i,j)]; if(c!='#'&&c!='?')border=true;
    }
    Lattice open(g,t,false),frame(g,t,true); Field field(g.n);
    std::vector<Sample> samples;
    for(int chain=0;chain<16;chain++){
        Random rng; rng.s=251025u+uint32_t(chain)*104729u;
        auto& lat=!border&&chain%4==3?frame:open;
        auto road=draw(g,lat,rng,chain%2!=0);
        bool compatible=true;
        for(int j=0;j<h && compatible;j++)for(int i=0;i<w;i++){
            int q=g.id(i,j);char c=g.memory[q];
            if(c!='?' && c!='#' && !road[q]){compatible=false;break;}
        }
        if(!compatible)continue;
        Sample state=score(g,road,field),best=state;
        if(optimize)for(int step=0;step<24;step++){
            int added=-1,removed=-1;if(!change(g,lat,road,field,rng,added,removed))break;
            Sample test=score(g,road,field);
            double temperature=step<10?2.5:.85;
            if(test.error<=state.error || rng.uniform()<std::exp((state.error-test.error)/temperature)){
                state=test;if(state.error<=best.error)best=state;
            }else{road[added]=0;road[removed]=1;}
        }
        samples.push_back(best);
    }
    if(samples.empty())return;
    double minimum=1000,total=0,total2=0,err=0,exact=0;
    for(auto &s:samples)minimum=std::min(minimum,s.error);
    for(auto &s:samples){
        double weight=std::exp(-.65*(s.error-minimum));total+=weight;total2+=weight*weight;
        err+=weight*s.error;exact+=s.error==0;
        for(int k=0;k<3;k++){
            int count=0;for(int a=0;a<4;a++)if(s.dirs[k]&(1<<a))count++;
            for(int a=0;a<4;a++)if(s.dirs[k]&(1<<a))votes[a*3+k]+=float(weight/count);
        }
    }
    for(int j=0;j<24;j++)votes[j]/=float(total);
    meta[2]=float(minimum);meta[3]=float(err/total);meta[4]=float(total*total/total2);
    meta[5]=float(exact/samples.size());meta[6]=float(samples.size());
}
