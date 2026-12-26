// Conditional rectangular-ring grammar on publicly observed cells.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <intrin.h>
#include <memory>
#include <random>
#include <unordered_map>
#include <vector>
using U64=std::uint64_t;
using RNG=std::mt19937_64;
struct Box {int l,t,r,b;};
static int code(Box a){return a.l+(a.t<<6)+(a.r<<12)+(a.b<<18);}
static Box unpack(int n){return {n&63,(n>>6)&63,(n>>12)&63,(n>>18)&63};}
static U64 span(int l,int r){return (r==63?~U64(0):(U64(1)<<(r+1))-1)&(~U64(0)<<l);}
static int count(U64 x){return static_cast<int>(__popcnt64(x));}
static double unit(RNG& r){return std::generate_canonical<double,53>(r);}
static int coord(U64 bits,RNG& rng){
    int i=std::uniform_int_distribution<int>(0,count(bits)-1)(rng);
    while(i-->0)bits&=bits-1;
    unsigned long result;_BitScanForward64(&result,bits);return int(result);
}
struct Evidence {
    int w,h;int pref[65][65]{};
    U64 roads_y[64]{},roads_x[64]{},walls_y[64]{},walls_x[64]{};
    Evidence(int width,int height,const unsigned char* obs):w(width),h(height){
        for(int y=0;y<h;++y)for(int x=0;x<w;++x){
            int q=obs[y*w+x];bool road=q==2;
            if(q==1){walls_y[y]|=U64(1)<<x;walls_x[x]|=U64(1)<<y;}
            if(road){roads_y[y]|=U64(1)<<x;roads_x[x]|=U64(1)<<y;}
            pref[y+1][x+1]=pref[y][x+1]+pref[y+1][x]-pref[y][x]+int(road);
        }
    }
    int roads(int l,int t,int r,int b)const{
        if(l>r||t>b)return 0;
        return pref[b+1][r+1]-pref[t][r+1]-pref[b+1][l]+pref[t][l];
    }
    bool perimeter(Box o)const{
        return !(((walls_y[o.t]|walls_y[o.b])&span(o.l,o.r))||
                 ((walls_x[o.l]|walls_x[o.r])&span(o.t,o.b)));
    }
};
struct Side {U64 choices;bool off;int dimension;};
struct Shell {std::array<Side,4> sides;std::array<double,16> mass{};double z=0.;};
static Side side(const U64* walls,const U64* roads,int from,int to,int l,int r){
    U64 blocked=0,required=0,range=span(l,r);
    for(int k=from;k<=to;++k){blocked|=walls[k];required|=roads[k];}
    required&=range;
    U64 good=range&~blocked;
    if(required)good=(required&(required-1))?0:good&required;
    return {good,required==0,r-l+1};
}
struct Option {int child;double cumulative;};
struct Node {double mass=0.;std::vector<Option> options;};
struct Budget{};
struct Law {
    const Evidence& e;int mode,swap,limit;
    std::unordered_map<int,Node> nodes;
    Law(const Evidence& evidence,int law,int transpose,int cap):e(evidence),mode(law),swap(transpose),limit(cap){}
    Shell shell(Box o,Box i)const{
        Shell s{};
        if(e.roads(o.l+1,o.t+1,i.l-1,i.t-1)||e.roads(i.r+1,o.t+1,o.r-1,i.t-1)||
           e.roads(o.l+1,i.b+1,i.l-1,o.b-1)||e.roads(i.r+1,i.b+1,o.r-1,o.b-1))return s;
        s.sides={side(e.walls_y,e.roads_y,o.t+1,i.t-1,i.l,i.r),
                 side(e.walls_x,e.roads_x,i.r+1,o.r-1,i.t,i.b),
                 side(e.walls_y,e.roads_y,i.b+1,o.b-1,i.l,i.r),
                 side(e.walls_x,e.roads_x,o.l+1,i.l-1,i.t,i.b)};
        const double joint[5]={0.,1./16.,1./12.,1./16.,0.};
        double on[4];
        for(int j=0;j<4;++j){
            const auto v=s.sides[j];on[j]=double(count(v.choices))/v.dimension;
            if(!v.off&&!v.choices)return s;
        }
        for(int m=0;m<16;++m){
            double p=mode?joint[count(m)]:1./16.;
            for(int j=0;j<4&&p>0;++j)p*=((m>>j)&1)?on[j]:double(s.sides[j].off);
            s.mass[m]=p;s.z+=p;
        }
        return s;
    }
    double solve(Box o){
        if(!e.perimeter(o))return 0.;
        int id=code(o);auto found=nodes.find(id);
        if(found!=nodes.end())return found->second.mass;
        if(int(nodes.size())>=limit)throw Budget{};
        Node& n=nodes[id];int stop=0;
        for(int dl=2;dl<=4;++dl)for(int dt=2;dt<=4;++dt)
        for(int dr=2;dr<=4;++dr)for(int db=2;db<=4;++db){
            Box i{o.l+dl,o.t+dt,o.r-dr,o.b-db};
            if(i.r-i.l<(swap?2:3)||i.b-i.t<(swap?3:2)){++stop;continue;}
            if(!e.perimeter(i))continue;
            double z=shell(o,i).z;
            if(z==0.)continue;
            double contribution=z*solve(i)/81.;
            if(contribution>0.){n.mass+=contribution;n.options.push_back({code(i),n.mass});}
        }
        if(stop&&!e.roads(o.l+1,o.t+1,o.r-1,o.b-1)){
            n.mass+=double(stop)/81.;n.options.push_back({-1,n.mass});
        }
        return n.mass;
    }
    void draw(Box o,RNG& rng,unsigned char* out){
        for(;;){
            for(int x=o.l;x<=o.r;++x)out[o.t*e.w+x]=out[o.b*e.w+x]=1;
            for(int y=o.t;y<=o.b;++y)out[y*e.w+o.l]=out[y*e.w+o.r]=1;
            const auto& n=nodes.at(code(o));double u=unit(rng)*n.mass;
            auto at=std::upper_bound(n.options.begin(),n.options.end(),u,[](double v,const Option& q){return v<q.cumulative;});
            if(at==n.options.end())--at;
            if(at->child<0)return;
            Box i=unpack(at->child);auto s=shell(o,i);double t=unit(rng)*s.z;int m=0;
            while(m<15&&t>=s.mass[m]){t-=s.mass[m];++m;}
            if(s.mass[m]==0.){for(m=15;m>=0&&s.mass[m]==0.;--m){}}
            for(int j=0;j<4;++j)if((m>>j)&1){
                int c=coord(s.sides[j].choices,rng);
                if(j==0)for(int y=o.t+1;y<i.t;++y)out[y*e.w+c]=1;
                if(j==1)for(int x=i.r+1;x<o.r;++x)out[c*e.w+x]=1;
                if(j==2)for(int y=i.b+1;y<o.b;++y)out[y*e.w+c]=1;
                if(j==3)for(int x=o.l+1;x<i.l;++x)out[c*e.w+x]=1;
            }
            o=i;
        }
    }
};
// fixture>=0 fixes frame and swap only in the registered synthetic test. 0=impossible, 2=unfinished.
extern "C" __declspec(dllexport) int rings88(int w,int h,const unsigned char* obs,int mode,int k,
    int cap,int fixture,U64 seed,unsigned char* roads,double* mass,int* states,int* frames){
    if(w<2||h<2||w>64||h>64||k<1||cap<1)return -1;
    Evidence e(w,h,obs);std::array<std::unique_ptr<Law>,4> laws;std::array<Box,4> outer{};
    std::array<double,4> prior{};double total_prior=0.,total=0.;
    for(int j=0;j<4;++j){
        int frame=j/2,swap=j%2;int a=w-2*frame,b=h-2*frame;
        if(fixture>=0){if(j!=fixture||a<2||b<2)continue;}
        else if((swap?b:a)<14||(swap?b:a)>48||(swap?a:b)<11||(swap?a:b)>34)continue;
        outer[j]={frame,frame,w-1-frame,h-1-frame};
        prior[j]=fixture>=0?1.:(frame?.23:.77)*.5;total_prior+=prior[j];
    }
    if(!total_prior)return 0;
    for(int j=0;j<4;++j)if(prior[j]>0.){
        auto o=outer[j];
        if(e.roads(o.l,o.t,o.r,o.b)!=e.roads(0,0,w-1,h-1))continue;
        laws[j]=std::make_unique<Law>(e,mode,j%2,cap);
        try{mass[j]=laws[j]->solve(o)*prior[j]/total_prior;}
        catch(Budget&){states[j]=int(laws[j]->nodes.size());return 2;}
        states[j]=int(laws[j]->nodes.size());total+=mass[j];
    }
    if(total==0.)return 0;
    RNG rng(seed);
    for(int q=0;q<k;++q){
        double u=unit(rng)*total;int j=0;
        while(j<3&&u>=mass[j]){u-=mass[j];++j;}
        if(!mass[j]){for(j=3;j>=0&&!mass[j];--j){}}
        frames[q]=j;laws[j]->draw(outer[j],rng,roads+q*w*h);
        for(int t=0;t<w*h;++t)if((obs[t]==2&&!roads[q*w*h+t])||(obs[t]==1&&roads[q*w*h+t]))return -2;
    }
    return 1;
}
extern "C" __declspec(dllexport) int paths88(int w,int h,int k,const unsigned char* roads,int pos,
     short* distance,unsigned char* first,unsigned char* connected){
    int n=w*h;if(w>64||h>64||w<=0||h<=0||pos<0||pos>=n)return -1;
    const int dx[8]={0,1,0,-1,1,1,-1,-1},dy[8]={-1,0,1,0,-1,1,1,-1};
    std::vector<int> queue(n);
    for(int j=0;j<k;++j){
        const auto* r=roads+j*n;auto* d=distance+j*n;auto* f=first+j*n;
        std::fill(d,d+n,short(-1));if(!r[pos])return -2;
        queue[0]=pos;int head=0,tail=1;d[pos]=0;
        while(head<tail){
            int u=queue[head++],x=u%w,y=u/w;
            for(int a=0;a<8;++a){
                int xx=x+dx[a],yy=y+dy[a];
                if(xx<0||xx>=w||yy<0||yy>=h)continue;
                int v=yy*w+xx;if(!r[v])continue;
                if(dx[a]&&dy[a]&&(!r[y*w+xx]||!r[yy*w+x]))continue;
                unsigned char bits=u==pos?static_cast<unsigned char>(1<<a):f[u];
                if(d[v]<0){d[v]=d[u]+1;f[v]=bits;queue[tail++]=v;}
                else if(d[v]==d[u]+1){f[v]|=bits;}
            }
        }
        connected[j]=tail==std::count(r,r+n,1);
    }
    return 0;
}
