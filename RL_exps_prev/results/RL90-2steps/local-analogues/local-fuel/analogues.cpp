#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <vector>
#include <intrin.h>
using Mask=uint64_t;
static const int dx[8]={0,1,0,-1,1,1,-1,-1},dy[8]={-1,0,1,0,-1,1,1,-1};
struct Rec {
    Mask walls;
    uint16_t geo;
    uint8_t pattern,df,dr,par,fl,fh,rl,rh;
    int8_t bx,by,fx,fy,rx,ry;
};
static_assert(sizeof(Rec)==24);
static std::vector<Rec> all;
static std::array<int,256*64+1> starts;
static int ng=0;
static int bucket(const Rec& r){return r.pattern*64+r.df;}
static void transform(int& x,int& y,int t){
    if(t&1)std::swap(x,y);if(t&2)x=-x;if(t&4)y=-y;
}
static int code(int x,int y){for(int a=0;a<8;a++)if(dx[a]==x&&dy[a]==y)return a;return -1;}
static std::array<int,2> closest(const std::vector<int>& sites,int x,int y,int w){
    int best=99999,tx=100,ty=100;
    for(int s:sites){int a=s%w-x,b=s/w-y,d=a*a+b*b;
        if(d<best){best=d;tx=a;ty=b;}else if(d==best){tx=ty=100;}}
    return {tx,ty};
}
extern "C" __declspec(dllexport) void clear_index(){all.clear();ng=0;}
extern "C" __declspec(dllexport) int add_grid(const char* map,int w,int h,int geo){
    if(w*h<9||w>100||h>100||geo<0||geo>=65535)return -1;
    int n=w*h;std::vector<std::array<int,8>> edge(n);std::vector<int> f,r;int goal=-1;
    auto wall=[&](int x,int y){return x<0||x>=w||y<0||y>=h||map[y*w+x]=='#';};
    for(int p=0;p<n;p++){
        if(map[p]=='F')f.push_back(p);if(map[p]=='R')r.push_back(p);if(map[p]=='B')goal=p;
        int x=p%w,y=p/w;edge[p].fill(-1);if(wall(x,y))continue;
        for(int a=0;a<8;a++){int xx=x+dx[a],yy=y+dy[a];if(!wall(xx,yy)&&!wall(x,yy)&&!wall(xx,y))edge[p][a]=yy*w+xx;}}
    if(goal<0||f.empty()||r.empty())return -2;
    auto bfs=[&](const std::vector<int>& seeds){std::vector<int>d(n,999),q=seeds;for(int p:seeds)d[p]=0;
        for(size_t i=0;i<q.size();i++){int u=q[i];for(int v:edge[u])if(v>=0&&d[v]>d[u]+1){d[v]=d[u]+1;q.push_back(v);}}return d;};
    auto fd=bfs(f),rd=bfs(r);int total=0;
    for(int p=0;p<n;p++){
        if(fd[p]>26||rd[p]>=255)continue;
        int x=p%w,y=p/w;Rec a{};a.geo=geo;a.df=fd[p];a.dr=rd[p];a.par=(x&1)+2*(y&1);
        a.bx=goal%w-x;a.by=goal/w-y;auto fs=closest(f,x,y,w),rs=closest(r,x,y,w);
        a.fx=fs[0];a.fy=fs[1];a.rx=rs[0];a.ry=rs[1];
        for(int j=-3;j<=3;j++)for(int i=-3;i<=3;i++)if(wall(x+i,y+j))a.walls|=Mask(1)<<((j+3)*7+i+3);
        for(int d=0;d<8;d++){
            if(wall(x+dx[d],y+dy[d]))a.pattern|=1<<d;
            int v=edge[p][d];if(v<0)continue;int bit=1<<d;
            if(fd[v]<fd[p])a.fl|=bit;if(fd[v]>fd[p])a.fh|=bit;
            if(rd[v]<rd[p])a.rl|=bit;if(rd[v]>rd[p])a.rh|=bit;}
        all.push_back(a);total++;
    }
    ng=std::max(ng,geo+1);return total;
}
static void buckets(){size_t off=0;for(size_t b=0;b<starts.size();b++){while(off<all.size()&&bucket(all[off])<(int)b)off++;starts[b]=(int)off;}}
extern "C" __declspec(dllexport) int store_index(const char* path){
    std::stable_sort(all.begin(),all.end(),[](const Rec& a,const Rec& b){return bucket(a)<bucket(b);});buckets();
    std::ofstream out(path,std::ios::binary);int header[4]={0x414e4131,int(all.size()),ng,int(sizeof(Rec))};
    out.write((char*)header,sizeof(header));out.write((char*)all.data(),all.size()*sizeof(Rec));return out.good()?header[1]:-1;
}
extern "C" __declspec(dllexport) int load_index(const char* path){
    std::ifstream in(path,std::ios::binary);int h[4]={};in.read((char*)h,sizeof(h));
    if(h[0]!=0x414e4131||h[1]<1||h[1]>12000000||h[2]<1||h[2]>65535||h[3]!=sizeof(Rec))return -1;
    all.resize(h[1]);ng=h[2];in.read((char*)all.data(),all.size()*sizeof(Rec));if(!in)return -2;buckets();return h[1];
}
struct Best {int cost=99999,n=0;std::array<int,8> hit{};};
static int cheb(int a,int b){return std::max(std::abs(a),std::abs(b));}
static int Delta(int lo,int hi,int a){return !!(hi&(1<<a))-!!(lo&(1<<a));}
extern "C" __declspec(dllexport) int query(const char* patch,const int* args,int mode,double* probs,int* stats){
    // args: previous offset, gauges, previous-minus-now, position/shape, goal, visible F and R offsets.
    if(ng<=0||mode<0||mode>4)return -1;
    int df=args[2],dr=args[3];if(df<1||df>24)return -2;
    std::vector<Best> best(ng);int visited=0;
    for(int t=0;t<8;t++){
        int px=args[6],py=args[7],w=args[8],h=args[9];if(t&1){std::swap(px,py);std::swap(w,h);}
        if(t&2)px=w-1-px;if(t&4)py=h-1-py;
        int bx=args[10],by=args[11],fx=args[12],fy=args[13],rx=args[14],ry=args[15];
        bool hasf=fx!=100,hasr=rx!=100;transform(bx,by,t);transform(fx,fy,t);transform(rx,ry,t);
        int xx=args[0],yy=args[1];transform(xx,yy,t);int previous=code(xx,yy);if(previous<0)return -3;
        Mask walls=0,known=0;int pattern=0,mapdir[8];
        for(int i=0;i<8;i++){xx=dx[i];yy=dy[i];transform(xx,yy,t);mapdir[i]=code(xx,yy);}
        for(int y=-3;y<=3;y++)for(int x=-3;x<=3;x++){
            char c=patch[(y+3)*7+x+3];if(c=='?')continue;xx=x;yy=y;transform(xx,yy,t);
            Mask b=Mask(1)<<((yy+3)*7+xx+3);known|=b;if(c=='#'){walls|=b;int a=code(xx,yy);if(a>=0)pattern|=1<<a;}}
        int lo=pattern*64+std::max(0,df-2),hi=pattern*64+df+3;
        for(int j=starts[lo];j<starts[hi];j++){
            auto &r=all[j];visited++;int c=5*std::abs(r.df-df)+std::min(12,std::abs(r.dr-dr));
            if(mode!=1)c+=3*int(__popcnt64((r.walls^walls)&known));
            if(mode!=2)c+=7*((Delta(r.fl,r.fh,previous)!=args[4])+(Delta(r.rl,r.rh,previous)!=args[5]));
            if(mode!=3){
                c+=std::min(6,cheb(r.bx-bx,r.by-by)/3);
                if(hasf)c+=std::min(8,cheb(r.fx-fx,r.fy-fy));if(hasr)c+=std::min(8,cheb(r.rx-rx,r.ry-ry));}
            if(mode!=4)c+=((r.par&1)!=(px&1))+((r.par>>1)!=(py&1));
            auto &b=best[r.geo];if(c>b.cost)continue;
            if(c<b.cost){b.cost=c;b.n=0;b.hit.fill(0);}b.n++;
            for(int a=0;a<8;a++)b.hit[a]+=!!(r.fl&(1<<mapdir[a]));
        }
    }
    std::vector<int> costs;for(auto &b:best)if(b.n)costs.push_back(b.cost);stats[0]=visited;stats[1]=(int)costs.size();stats[2]=0;stats[3]=-1;
    std::fill(probs,probs+8,.5);if(costs.empty())return 0;
    std::sort(costs.begin(),costs.end());int low=costs[0],top=costs[std::min<int>(47,(int)costs.size()-1)];stats[3]=low;
    double total=2;std::fill(probs,probs+8,1.);
    for(auto&b:best)if(b.n&&b.cost<=top){double weight=std::exp(-(b.cost-low)/6.);total+=weight;stats[2]++;
        for(int a=0;a<8;a++)probs[a]+=weight*b.hit[a]/b.n;}
    for(int a=0;a<8;a++)probs[a]/=total;
    return 1;
}
