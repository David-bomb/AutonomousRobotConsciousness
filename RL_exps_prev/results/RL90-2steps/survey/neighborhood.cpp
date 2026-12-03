// Shortest-path directions in actual training neighborhoods with the same gauge and offset.
#include "paths.cpp"
#include <intrin.h>
namespace {
struct Window { uint64_t bits[2]{}; };
struct Terrain { Window center; uint64_t target; uint8_t descend,flat,kind,pad[5]{}; };
struct Pool {int count=0;vector<Terrain> items;};
map<int,Pool> terrains;
constexpr int keep=192;
const int max_distance=42;

pair<int,int> restore(int x,int y,int t){
    if(t&2)x=-x;if(t&4)y=-y;if(t&1)swap(x,y);
    return {x,y};
}
Window window(const char* m,int w,int h,int p,int t,bool known){
    Window out;
    for(int iy=-5;iy<=5;++iy)for(int ix=-5;ix<=5;++ix){
        auto [rx,ry]=restore(ix,iy,t);
        int x=p%w+rx,y=p/w+ry,i=(iy+5)*11+ix+5;
        char c=x>=0&&y>=0&&x<w&&y<h?m[y*w+x]:'#';
        if(known? c!='?' : c=='#')out.bits[i/64]|=uint64_t(1)<<(i%64);
    }
    return out;
}
uint64_t small(const Window& b){
    uint64_t r=0;
    for(int y=2;y<=8;++y)for(int x=2;x<=8;++x){
        int i=y*11+x;
        r|=((b.bits[i/64]>>(i%64))&1ull)<<((y-2)*7+x-2);
    }
    return r;
}
int countbits(uint64_t x){return int(__popcnt64(x));}
}
extern "C" __declspec(dllexport) void add_terrain(const char* m,int w,int h,int kind){
    init();Board board(m,w,h);int n=w*h;
    vector<array<Window,8>> patch(n);
    vector<array<uint64_t,8>> core(n);
    for(int p=0;p<n;++p)if(board.road(p))for(int t=0;t<8;++t){
        patch[p][t]=window(m,w,h,p,t,false);core[p][t]=small(patch[p][t]);
    }
    vector<int> targets;
    for(int i=0;i<n;++i)if(board.road(i))targets.push_back(i);
    shuffle(targets.begin(),targets.end(),rng);
    for(int site:targets){
        auto d=board.dist(site);
        for(int p:targets){
            if(d[p]<1||d[p]>max_distance)continue;
            auto o=align(p%w,p/w,site%w-p%w,site/w-p/w,d[p]);
            auto& g=terrains[o.key];++g.count;
            int j=g.count<=keep?g.count-1:int(rng()%g.count);
            if(j>=keep)continue;
            Terrain ex{};ex.center=patch[p][o.t];ex.target=core[site][o.t];ex.kind=uint8_t(kind);
            for(int a=0;a<8;++a){
                int v=board.known[p][a];if(v<0)continue;
                uint8_t bit=uint8_t(1<<actions[o.t][a]);
                if(d[v]<d[p])ex.descend|=bit;
                if(d[v]==d[p])ex.flat|=bit;
            }
            if(j==int(g.items.size()))g.items.push_back(ex);else g.items[j]=ex;
        }
    }
}
extern "C" __declspec(dllexport) int write_terrain(const char* name){
    ofstream out(name,ios::binary);
    for(auto& [key,g]:terrains){
        int header[]={key,g.count,int(g.items.size())};out.write((char*)header,sizeof(header));
        out.write((char*)g.items.data(),g.items.size()*sizeof(Terrain));
    }
    return out?int(terrains.size()):-1;
}
extern "C" __declspec(dllexport) int load_terrain(const char* name){
    init();terrains.clear();ifstream in(name,ios::binary);int h[3];
    while(in.read((char*)h,sizeof(h))){
        if(h[2]<1||h[2]>keep||h[1]<h[2])return -1;
        auto& g=terrains[h[0]];g.count=h[1];g.items.resize(h[2]);
        if(!in.read((char*)g.items.data(),h[2]*sizeof(Terrain)))return -1;
    }
    return int(terrains.size());
}
extern "C" __declspec(dllexport) void terrain_votes(const char* m,int w,int h,int p,int old_action,
        const int* sites,const int* obs,const int* prev,double* out){
    constexpr int channels=12;fill(out,out+8*2*channels,0.);
    for(int k=0;k<2;++k){
        if(obs[k]<1||obs[k]>max_distance)continue;
        for(int s=2*k;s<2*k+2;++s){
            int site=sites[s];auto o=align(p%w,p/w,site%w-p%w,site/w-p/w,obs[k]);
            auto it=terrains.find(o.key);if(it==terrains.end())continue;
            auto& g=it->second;int t=o.t;
            auto center=window(m,w,h,p,t,false),mask=window(m,w,h,p,t,true);
            uint64_t target=small(window(m,w,h,site,t,false)),target_mask=small(window(m,w,h,site,t,true));
            uint64_t center3=small(center),mask3=small(mask);
            for(auto& ex:g.items){
                if(old_action>=0 && prev[k]>=0){
                    int bit=1<<actions[t][old_action];
                    int old=obs[k]+((ex.descend&bit)?-1:(ex.flat&bit)?0:1);
                    if(old<prev[k])continue;
                }
                uint64_t e0=(center.bits[0]^ex.center.bits[0])&mask.bits[0];
                uint64_t e1=(center.bits[1]^ex.center.bits[1])&mask.bits[1];
                int diff=countbits(e0)+countbits(e1),tgt=countbits((target^ex.target)&target_mask);
                uint64_t inner=(small(ex.center)^center3)&mask3;
                constexpr uint64_t immediate=(7ull<<16)|(7ull<<23)|(7ull<<30);
                int local=countbits(inner&immediate);
                if(local>0)continue;
                int penalty=diff+countbits(inner)+tgt;
                double natural=double(g.count)/g.items.size(),likelihood=exp(-.34*penalty);
                double weights[6]={natural*likelihood,natural*exp(-.13*penalty),
                    natural*exp(-.8*penalty),likelihood,natural*exp(-.22*diff-.65*tgt),natural*likelihood*(ex.kind==1?1.:0.)};
                for(int a=0;a<8;++a)for(int j=0;j<6;++j){
                    double* col=out+(a*2+k)*channels;
                    if(ex.descend&(1<<actions[t][a]))col[j]+=weights[j];
                    col[j+6]+=weights[j];
                }
            }
        }
    }
}
