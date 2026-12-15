// Reuse the exact known-edge / diagonal geometry of the frozen spatial baseline.
#include "../../E-0020/spatial/spatial.cpp"
#include <queue>

namespace {
constexpr int slots=64, nf=15, na=7;
using Field=std::vector<float>;
using Entry=std::pair<float,int>;
int cheb(const Grid& g,int a,int b){
    return std::max(std::abs(a%g.stride-b%g.stride),std::abs(a/g.stride-b/g.stride));
}
// Test if ANY component avoiding this service can explain all ordinary evidence.
// Choice of the observation centre cannot affect the answer.
bool forced_anywhere(const Grid& g,char kind){
    int total=0;
    auto evidence=[&](int q){
        int x=q%g.stride,y=q/g.stride;
        return x>=1 && x<=g.w && y>=1 && y<=g.h && g.cell[q]!='?' && g.cell[q]!='F' && g.cell[q]!='R';
    };
    for(int q=0;q<g.n;++q)total+=evidence(q);
    Vec mark(g.n,-1); std::vector<unsigned char> seen(g.n,0);
    for(int seed=0;seed<g.n;++seed){
        if(!g.center[seed]||g.cell[seed]==kind||seen[seed])continue;
        Vec queue{seed};seen[seed]=1;int count=0;
        auto cover=[&](int v){if(mark[v]!=seed){mark[v]=seed;count+=evidence(v);}};
        for(size_t i=0;i<queue.size();++i){
            int q=queue[i];cover(q);
            for(int a=0;a<8;++a){
                int z=q+g.delta[a];cover(z);
                if(g.edge[q][a]!=1||!g.center[z]||g.cell[z]==kind||seen[z])continue;
                seen[z]=1;queue.push_back(z);
            }
        }
        if(count==total)return false;
    }
    return total!=0;
}

Field residual_routes(const Grid& g,const std::vector<Entry>& sources,float wall_ratio){
    Field d(g.n,1e6f);
    std::priority_queue<Entry,std::vector<Entry>,std::greater<Entry>> q;
    for(auto src:sources){if(src.first<d[src.second]){d[src.second]=src.first;q.push(src);}}
    while(!q.empty()){
        auto [length,p]=q.top();q.pop();if(length>d[p])continue;
        for(int a=0;a<8;++a){
            int link=g.edge[p][a];if(!link)continue;
            int z=p+g.delta[a];
            float cost=link==1?1.f:1.35f+wall_ratio*(.9f+(a>=4?1.5f:0.f));
            float nd=length+cost;
            if(nd<d[z]){d[z]=nd;q.emplace(nd,z);}
        }
    }
    return d;
}
Vec known_from(const Grid& g,int source){
    Vec d(g.n,inf),q{source};d[source]=0;
    for(size_t i=0;i<q.size();++i){
        int p=q[i];
        for(int a=0;a<8;++a){
            int z=p+g.delta[a];
            if(g.edge[p][a]==1 && d[z]==inf){d[z]=d[p]+1;q.push_back(z);}
        }
    }
    return d;
}
}

extern "C" __declspec(dllexport) void frontier_features(
    const char* m,int w,int h,int x,int y,int bx,int by,int f,int r,int last,int moved,int use_paths,
    float* terminals,float* action,unsigned char* mask,float* current){
    Grid g(m,w,h);int p=g.id(x,y),b=g.id(bx,by),readings[]={f,r};
    int walls=0,revealed=0;
    for(int j=0;j<h;++j)for(int i=0;i<w;++i){
        char c=g.cell[g.id(i,j)];walls+=c=='#';revealed+=c!='?';
    }
    const float ratio=float(walls)/std::max(1,revealed);
    float serviced[2]{},need[2]{};
    for(int k=0;k<2;++k)if(!g.sites[k].empty()){
        bool soft=std::any_of(g.sites[k].begin(),g.sites[k].end(),[&](int z){return g.center[z]!=0;});
        serviced[k]=forced_anywhere(g,k==0?'F':'R')?1.f:(soft?.83f:0.f);
        // A service retains a small benefit after an earlier visit: capacity is finite.
        need[k]=(k==0?1.9f:1.7f)*(1.f-.95f*serviced[k]);
    }
    auto goal=residual_routes(g,{{0.f,b}},ratio);
    Field after[2];
    for(int k=0;k<2;++k){
        int other=1-k;
        std::vector<Entry> sources{{0.f,b}};
        for(int z:g.sites[other])sources.emplace_back(goal[z]/(1.f+need[other]),z);
        after[k]=residual_routes(g,sources,ratio);
    }
    float prefix=1+need[0]+need[1];
    std::vector<Entry> sources{{0.f,b}};
    for(int k=0;k<2;++k)for(int z:g.sites[k]){
        sources.emplace_back(after[k][z]*(1.f+need[1-k])/prefix,z);
    }
    auto residual=residual_routes(g,sources,ratio);
    Vec from=known_from(g,p);
    std::vector<Entry> candidates;
    bool reached_b=(g.cell[b]!='?' && from[b]<inf);
    for(int z=0;z<g.n;++z){
        if(z==b||from[z]==inf||g.cell[z]=='?'||g.cell[z]=='#'||!g.unknown[z])continue;
        // The extra observation is worth a fraction of a known step.
        candidates.emplace_back(std::max(.01f,residual[z]-.16f*g.unknown[z]),z);
    }
    std::sort(candidates.begin(),candidates.end());
    if(int(candidates.size())>slots-int(reached_b))candidates.resize(slots-int(reached_b));
    if(reached_b)candidates.insert(candidates.begin(),{0,b});
    for(size_t j=0;j<candidates.size();++j){
        int z=candidates[j].second;float* t=terminals+j*nf;
        t[0]=1;t[1]=candidates[j].first;t[2]=z==b;t[3]=std::log1p(goal[z])/4;
        for(int k=0;k<2;++k){
            int nearest=100;
            for(int site:g.sites[k])nearest=std::min(nearest,cheb(g,site,z));
            t[4+k]=std::log1p(float(nearest))/4;t[6+k]=serviced[k];
        }
        t[8]=g.unknown[z]/8.f;t[9]=std::min(3.f,(goal[z]-residual[z])/20.f);
        t[10]=std::count(g.edge[z].begin(),g.edge[z].end(),1)/8.f;
        t[11]=g.cell[z]=='F';t[12]=g.cell[z]=='R';t[13]=ratio;
        t[14]=std::log1p(float(std::max(w,h)))/4;
        current[j]=float(use_paths?from[z]:cheb(g,p,z));
    }
    for(int a=0;a<8;++a){
        if(g.edge[p][a]!=1)continue;
        mask[a]=1;
        int z=p+g.delta[a];float* row=action+a*(slots+na);
        Vec d=use_paths?known_from(g,z):Vec();
        for(size_t j=0;j<candidates.size();++j){
            int dest=candidates[j].second;
            row[j]=float(use_paths?d[dest]:cheb(g,z,dest));
        }
        float* v=row+slots;
        v[0]=g.unknown[z]/5.f;
        v[1]=moved && last>=0 && g.delta[a]==-g.delta[last];
        v[2]=float(cheb(g,p,b)-cheb(g,z,b));
        for(int k=0;k<2;++k){
            int best=inf;
            for(int site:g.sites[k])best=std::min(best,cheb(g,z,site));
            v[3+k]=readings[k]>=0 && best>=readings[k] && !serviced[k];
            v[5+k]=g.cell[z]==(k==0?'F':'R');
        }
    }
}
