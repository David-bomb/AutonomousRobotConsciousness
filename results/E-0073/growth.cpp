// Conditioned growth on a logical rectangular lattice, and uniform spanning trees.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <vector>
using std::vector;
using RNG=std::mt19937_64;
static double unit(RNG& r){return std::generate_canonical<double,53>(r);}
static int integer(RNG& r,int n){return std::uniform_int_distribution<int>(0,n-1)(r);}
struct DSU {
    vector<int> p;
    explicit DSU(int n):p(n){std::iota(p.begin(),p.end(),0);}
    int find(int a){while(a!=p[a]){p[a]=p[p[a]];a=p[a];}return a;}
    bool join(int a,int b){a=find(a);b=find(b);p[a]=b;return a!=b;}
};
struct Arc {int v,e;};
struct Particle {
    vector<int> active;
    vector<unsigned char> seen,tree;
    DSU components;
    int ancestor; double recent,weight;
    Particle(int n,int m,const DSU& d,int root,int label,double prob):
      active(1,root),seen(n),tree(m),components(d),ancestor(label),recent(prob),weight(1.){seen[root]=1;}
};
struct Event {int index,v,edge;double cumulative;};
static double advance(Particle& s,const vector<vector<Arc>>& adj,const int* kind,RNG& rng,vector<Event>& opts){
    opts.clear();
    int size=int(s.active.size());double z=0.;
    for(int i=0;i<size;++i){
        int u=s.active[i],k=0,t=0;
        std::array<Arc,4> good;
        for(auto a:adj[u])if(!s.seen[a.v]){
            ++k;
            if(kind[a.e]>0 || (kind[a.e]==0 && s.components.find(u)!=s.components.find(a.v)))good[t++]=a;
        }
        double prior=(1.-s.recent)/size+(i==size-1?s.recent:0.);
        if(k==0){z+=prior;opts.push_back({i,-1,-1,z});}
        else for(int j=0;j<t;++j){z+=prior/k;opts.push_back({i,good[j].v,good[j].e,z});}
    }
    if(opts.empty())return 0.;
    double needle=unit(rng)*z;
    auto it=std::upper_bound(opts.begin(),opts.end(),needle,[](double x,const Event& e){return x<e.cumulative;});
    if(it==opts.end())it=opts.end()-1;
    if(it->v<0)s.active.erase(s.active.begin()+it->index);
    else{
        s.components.join(s.active[it->index],it->v);
        s.active.push_back(it->v);s.seen[it->v]=1;s.tree[it->edge]=1;
    }
    return z;
}
// diag = log normalizer, zero events, resamples, min ESS, final ESS, ancestors, max weight
extern "C" __declspec(dllexport) int grow73(int n,int m,const int* ends,const int* kind,
  int K,double recent,uint64_t seed,unsigned char* out,double* weights,double* diag){
    if(n<1||m<0||K<1)return -1;
    RNG rng(seed);DSU base(n);vector<vector<Arc>> adj(n);
    for(int e=0;e<m;++e){
        int u=ends[2*e],v=ends[2*e+1];
        if(u<0||u>=n||v<0||v>=n||u==v)return -1;
        if(kind[e]==1&&!base.join(u,v))return 0;
        adj[u].push_back({v,e});adj[v].push_back({u,e});
        if(adj[u].size()>4||adj[v].size()>4)return -1;
    }
    vector<Particle> s;
    for(int j=0;j<K;++j){
        double p=recent<0?(unit(rng)<.19/.69?.96:0.):recent;
        s.emplace_back(n,m,base,integer(rng,n),j,p);
    }
    double logmass=0.;diag[3]=K;
    vector<Event> opts;opts.reserve(4*n);
    for(int step=0;step<2*n-1;++step){
        double sum=0.,ss=0.;
        for(auto& q:s)if(q.weight>0.){
            double z=advance(q,adj,kind,rng,opts);if(z==0.)++diag[1];
            q.weight*=z;sum+=q.weight;ss+=q.weight*q.weight;
        }
        if(!(sum>0.)){diag[0]=-std::numeric_limits<double>::infinity();diag[3]=0.;return 0;}
        double ess=sum*sum/ss;diag[3]=std::min(diag[3],ess);
        // Accumulating each event's normalizer keeps rare observations representable.
        logmass+=std::log(sum/K);
        for(auto& q:s)q.weight*=K/sum;
        if(step<2*n-2&&ess<K*.5){
            vector<Particle> next;next.reserve(K);
            double off=unit(rng),cum=s[0].weight;int idx=0;
            for(int j=0;j<K;++j){
                while(cum<=off+j && idx<K-1)cum+=s[++idx].weight;
                next.push_back(s[idx]);next.back().weight=1.;
            }
            s.swap(next);++diag[2];
        }
    }
    vector<int> labels(K);double squares=0.;
    for(int j=0;j<K;++j){
        if(s[j].weight>0.){
            if(!s[j].active.empty()||std::count(s[j].tree.begin(),s[j].tree.end(),1)!=n-1)return -2;
            for(int e=0;e<m;++e)if((kind[e]==1&&!s[j].tree[e])||(kind[e]<0&&s[j].tree[e]))return -2;
            labels[s[j].ancestor]=1;
        }
        std::copy(s[j].tree.begin(),s[j].tree.end(),out+j*m);
        weights[j]=s[j].weight/K;squares+=weights[j]*weights[j];diag[6]=std::max(diag[6],weights[j]);
    }
    diag[0]=logmass;diag[4]=1./squares;diag[5]=std::accumulate(labels.begin(),labels.end(),0);
    return 1;
}
extern "C" __declspec(dllexport) int ust73(int n,int m,const int* ends,const int* kind,int K,
  uint64_t seed,unsigned char* out){
    RNG rng(seed);DSU base(n);
    for(int e=0;e<m;++e)if(kind[e]==1&&!base.join(ends[2*e],ends[2*e+1]))return 0;
    vector<vector<Arc>> adj(n);vector<int> nodes;
    for(int u=0;u<n;++u)if(base.find(u)==u)nodes.push_back(u);
    for(int e=0;e<m;++e)if(!kind[e]){
        int u=base.find(ends[2*e]),v=base.find(ends[2*e+1]);
        if(u!=v){adj[u].push_back({v,e});adj[v].push_back({u,e});}
    }
    vector<int> stack={nodes[0]},ok(n);ok[nodes[0]]=1;
    for(size_t i=0;i<stack.size();++i)for(auto a:adj[stack[i]])if(!ok[a.v]){ok[a.v]=1;stack.push_back(a.v);}
    if(stack.size()!=nodes.size())return 0;
    for(int j=0;j<K;++j){
        auto row=out+j*m;for(int e=0;e<m;++e)row[e]=kind[e]==1;
        vector<int> in(n);vector<Arc> next(n);in[nodes.back()]=1;
        for(int start:nodes){
            int u=start;
            while(!in[u]){auto a=adj[u][integer(rng,int(adj[u].size()))];next[u]=a;u=a.v;}
            u=start;
            while(!in[u]){in[u]=1;auto a=next[u];row[a.e]=1;u=a.v;}
        }
    }
    return 1;
}
