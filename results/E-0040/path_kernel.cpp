// Deterministic path witnesses on the graph of the current public memory.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
constexpr int inf = 100000000;
constexpr int width = 14;
constexpr int dx[8] = {0,1,0,-1,1,1,-1,-1};
constexpr int dy[8] = {-1,0,1,0,-1,1,1,-1};
using Mask = std::vector<unsigned char>;
using Path = std::vector<int>;

uint32_t mix(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15;
    x *= 0x846ca68bu; return x ^ (x >> 16);
}

struct Edge { int to, xside, yside; };
struct Field { std::vector<int> d; std::vector<double> ways; };
struct Candidate { Path path; int action; std::vector<int> required; };

struct Grid {
    int n, w, p;
    std::vector<std::array<Edge,8>> adj;
    Mask all, known;
    std::array<std::vector<int>,2> sites;
    uint32_t seed;
    Grid(const char* cells,int h,int cols,int pos,int goal):n(h*cols),w(cols),p(pos),adj(n),
                     all(n),known(n),seed(2166136261u) {
        for(int i=0;i<n;++i) {
            all[i]=cells[i]!='#'; known[i]=all[i] && (cells[i]!='?' || i==goal);
            if(cells[i]=='F') sites[0].push_back(i);
            if(cells[i]=='R') sites[1].push_back(i);
            seed=(seed^static_cast<unsigned char>(cells[i]))*16777619u;
        }
        seed=mix(seed^static_cast<uint32_t>(p));
        for(int i=0;i<n;++i) {
            int x=i%w,y=i/w;
            for(int a=0;a<8;++a) {
                int xx=x+dx[a],yy=y+dy[a];
                Edge e{-1,-1,-1};
                if(xx>=0 && xx<w && yy>=0 && yy<h && all[i] && all[yy*w+xx]
                        && all[y*w+xx] && all[yy*w+x]) e={yy*w+xx,y*w+xx,yy*w+x};
                adj[i][a]=e;
            }
        }
    }

    Field wave(const Mask& open,const std::vector<int>& roots,int skip=-1,bool count=false) const {
        const double empty=-HUGE_VAL;
        Field f{std::vector<int>(n,inf),std::vector<double>(count?n:0,empty)};
        std::vector<int> queue; queue.reserve(n);
        for(int i:roots) if(i!=skip && open[i]) {
            f.d[i]=0; queue.push_back(i); if(count) f.ways[i]=0.;
        }
        for(size_t j=0;j<queue.size();++j) {
            int v=queue[j],step=f.d[v]+1;
            for(const auto& e:adj[v]) {
                int t=e.to;
                if(t<0 || t==skip || !open[t] || !open[e.xside] || !open[e.yside]) continue;
                if(f.d[t]>step) { f.d[t]=step; queue.push_back(t); }
                if(count && f.d[t]==step) {
                    double a=f.ways[t],b=f.ways[v];
                    f.ways[t]=a==empty?b:std::max(a,b)+std::log1p(std::exp(-std::abs(a-b)));
                }
            }
        }
        return f;
    }

    std::array<int,2> actual(const Mask& mask) const {
        auto f=wave(mask,{p});
        std::array<int,2> result{inf,inf};
        for(int k=0;k<2;++k) for(int s:sites[k]) result[k]=std::min(result[k],f.d[s]);
        return result;
    }

    bool descend(Path& path,const Field& f,uint32_t salt) const {
        while(f.d[path.back()]>0) {
            int here=path.back();
            if(f.d[here]==inf) return false;
            int offset=mix(salt^static_cast<uint32_t>(here))%8;
            int next=-1;
            for(int t=0;t<8;++t) {
                int nbor=adj[here][(t+offset)%8].to;
                if(nbor>=0 && f.d[nbor]+1==f.d[here]) {next=nbor; break;}
            }
            if(next<0) return false;
            path.push_back(next);
        }
        return true;
    }

    std::vector<int> footprint(const Path& path) const {
        std::vector<int> req;
        auto add=[&](int i){if(!known[i]) req.push_back(i);};
        for(size_t i=1;i<path.size();++i) {
            int a=path[i-1],b=path[i]; add(b); add(a-a%w+b%w); add(b-b%w+a%w);
        }
        std::sort(req.begin(),req.end());
        req.erase(std::unique(req.begin(),req.end()),req.end());
        return req;
    }

    void propose(int k,int a,const Field& first,const Field& services,const std::array<int,2>& d,
                 std::vector<Candidate>& output) const {
        if(d[k]<=0 || d[k]==inf) return;
        uint32_t salt=mix(seed^(173u*k+293u*a+703u*d[k]));
        std::vector<std::pair<uint32_t,int>> bridges;
        for(int v=0;v<n;++v) if(first.d[v]<inf && services.d[v]<inf && 1+first.d[v]+services.d[v]==d[k])
            bridges.emplace_back(mix(salt^static_cast<uint32_t>(v)),v);
        const auto limit=std::min<size_t>(12,bridges.size());
        std::partial_sort(bridges.begin(),bridges.begin()+limit,bridges.end());
        const size_t start=output.size();
        for(size_t j=0;j<limit && output.size()<start+3;++j) {
            const auto key=bridges[j].first;
            Path head{bridges[j].second};
            if(!descend(head,first,key)) continue;
            std::reverse(head.begin(),head.end());
            head.insert(head.begin(),p);
            if(!descend(head,services,mix(key))) continue;
            Mask used(n,0); bool simple=true;
            for(int v:head) { if(used[v]) {simple=false;break;} used[v]=1; }
            if(!simple || static_cast<int>(head.size())!=d[k]+1) continue;
            bool duplicate=false;
            for(size_t i=start;i<output.size();++i) if(output[i].path==head) {duplicate=true;break;}
            if(duplicate) continue;
            auto req=footprint(head); Mask opened=known;
            for(int i:req) opened[i]=1;
            auto m=actual(opened);
            if(m[k]==d[k] && m[1-k]>=d[1-k]) output.push_back({std::move(head),a,std::move(req)});
        }
    }
};
}

extern "C" __declspec(dllexport) int path_scores(const char* cells,int h,int w,int pos,int goal,
                        int df,int dr,int selected,float* out,int* meta) {
    if(!cells || h<=0 || w<=0 || pos<0 || pos>=h*w || goal<0 || goal>=h*w) return -1;
    Grid g(cells,h,w,pos,goal);
    std::array<int,2> d{df<0?inf:df,dr<0?inf:dr};
    std::array<Field,2> low{g.wave(g.all,g.sites[0],-1,true),g.wave(g.all,g.sites[1],-1,true)};
    std::array<Field,2> known{g.wave(g.known,g.sites[0]),g.wave(g.known,g.sites[1])};
    const bool tight=low[0].d[pos]==d[0] && low[1].d[pos]==d[1];
    std::array<std::vector<Candidate>,2> c;
    std::fill(out,out+2*8*width,0.f); std::fill(meta,meta+16,0);
    meta[10]=tight;
    auto scaled=[](int v){return static_cast<float>(std::log1p(std::min(v,200))/5.);};
    auto features=[&](int k,int a){return out+(8*k+a)*width;};
    for(int k=0;k<2;++k) {
        meta[k]=low[k].d[pos]>=inf?-1:low[k].d[pos];
        meta[2+k]=known[k].d[pos]>=inf?-1:known[k].d[pos];
        if(d[k]==inf || d[k]==0) c[k].push_back({{pos},-1,{}});
        for(int a=0;a<8;++a) {
            auto* f=features(k,a); int v=g.adj[pos][a].to;
            if(v<0) continue;
            f[0]=1; f[1]=d[k]<inf && d[k]>0; f[2]=d[k]<inf?scaled(d[k]):0.f;
            f[3]=d[k]<inf?std::min(40,std::max(0,d[k]-low[k].d[pos]))/20.f:0.f;
            f[4]=std::min(8,std::max(0,1+low[k].d[v]-low[k].d[pos]))/4.f;
            f[5]=known[k].d[v]<inf?scaled(known[k].d[v]):1.25f;
            f[6]=known[k].d[pos]<inf && known[k].d[pos]==d[k];
            f[7]=d[1-k]<inf?scaled(d[1-k]):0.f;
            if(d[k]>0 && d[k]<inf && d[k]==low[k].d[pos] && low[k].d[v]==d[k]-1)
                f[8]=static_cast<float>(std::exp(low[k].ways[v]-low[k].ways[pos]));
            f[13]=tight;
            if(tight && d[k]>0 && d[k]<inf) {
                f[10]=f[8]; f[12]=1.f;
                if(f[8]>0) f[11]=static_cast<float>(std::min(30.,std::log1p(std::exp(std::min(30.,low[k].ways[v]))))/8.);
            }
        }
    }
    auto known_start=g.wave(g.known,{pos});
    auto free_start=g.wave(g.all,{pos});
    if(selected>=0 && selected<g.n) {
        meta[11]=free_start.d[selected]==inf?-1:free_start.d[selected];
        meta[12]=known_start.d[selected]==inf?-1:known_start.d[selected];
    } else meta[11]=meta[12]=-1;
    if(tight) return 0;
    for(int a=0;a<8;++a) {
        int v=g.adj[pos][a].to;
        if(v<0) continue;
        auto first=g.wave(g.all,{v},pos);
        for(int k=0;k<2;++k) g.propose(k,a,first,low[k],d,c[k]);
    }
    std::vector<std::pair<uint32_t,std::pair<int,int>>> pairs;
    for(int i=0;i<static_cast<int>(c[0].size());++i) for(int j=0;j<static_cast<int>(c[1].size());++j)
        pairs.push_back({mix(g.seed^static_cast<uint32_t>(997*i+7*j)),{i,j}});
    std::sort(pairs.begin(),pairs.end());
    std::array<Mask,2> accepted{Mask(c[0].size()),Mask(c[1].size())};
    std::array<Mask,2> covered{Mask(9),Mask(9)};
    Mask tried(pairs.size());
    for(int pass=0;pass<2;++pass) for(size_t q=0;q<pairs.size() && meta[8]<48;++q) {
        int i=pairs[q].second.first,j=pairs[q].second.second;
        const auto& f=c[0][i]; const auto& r=c[1][j];
        if(tried[q] || (pass==0 && covered[0][f.action+1] && covered[1][r.action+1])) continue;
        tried[q]=1; covered[0][f.action+1]=covered[1][r.action+1]=1; ++meta[8];
        Mask opened=g.known;
        for(int t:f.required) opened[t]=1;
        for(int t:r.required) opened[t]=1;
        if(g.actual(opened)==d) {accepted[0][i]=accepted[1][j]=1; ++meta[9];}
    }
    for(int k=0;k<2;++k) {
        std::array<int,8> proposed{},ok{};
        for(size_t j=0;j<c[k].size();++j) if(c[k][j].action>=0) {
            int a=c[k][j].action; ++proposed[a]; ++meta[4+k];
            if(accepted[k][j]) {++ok[a];++meta[6+k];}
        }
        for(int a=0;a<8;++a) if(g.adj[pos][a].to>=0) {
            auto* f=features(k,a);
            f[9]=static_cast<float>(proposed[a])/std::max(1,meta[4+k]);
            f[10]=static_cast<float>(ok[a])/std::max(1,meta[6+k]);
            f[11]=static_cast<float>(std::log1p(ok[a])/8.); f[12]=meta[6+k]>0;
        }
    }
    return 0;
}
