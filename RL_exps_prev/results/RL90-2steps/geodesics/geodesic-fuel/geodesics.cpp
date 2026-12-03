// Necessary open cells of an exact-length geodesic, with both observed gauges.
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace {
constexpr int dx[8]={0,1,0,-1,1,1,-1,-1},dy[8]={-1,0,1,0,-1,1,1,-1};
constexpr int infinity=30000;
struct Edge {int end=-1, side1=-1, side2=-1;};
struct Bounds {std::vector<int> start,previous; bool valid=false;};
struct Result {
    int nodes=0, paths=0, minimum=10000, maximum=0, cut=0, shortcut=0, gauges=0, loops=0;
    double mass=0.; std::vector<int> witness;std::vector<char> certificate;
};

struct Search {
    int w,n,start,previous,df,dr,of,orr,cap,quota;
    bool joint=false;
    std::vector<char> optimistic,open,seen,is_fuel,is_repair;
    std::vector<int> fuels,repairs,lower,lower_repair,queue,path;
    std::vector<std::array<Edge,8>> edges;
    std::vector<Bounds> levels;
    Search(const char* mem,int width,int height,int s,int p,int goal,int f,int r,int oldf,int oldr,int budget,int max_paths):
        w(width),n(width*height),start(s),previous(p),df(f),dr(r),of(oldf),orr(oldr),cap(budget),quota(max_paths),
        optimistic(n),open(n),seen(n),is_fuel(n),is_repair(n),queue(n),edges(n),levels(f+1) {
        for(int i=0;i<n;++i){
            optimistic[i]=mem[i]!='#';
            open[i]=optimistic[i]&&(mem[i]!='?'||i==goal||i==start||i==previous);
            if(mem[i]=='F'){fuels.push_back(i);is_fuel[i]=1;}
            if(mem[i]=='R'){repairs.push_back(i);is_repair[i]=1;}
        }
        for(int i=0;i<n;++i)if(optimistic[i])for(int a=0;a<8;++a){
            int nx=i%w+dx[a],ny=i/w+dy[a];if(nx<0||nx>=w||ny<0||ny>=height)continue;
            int p1=i+dx[a],p2=i+dy[a]*w,j=p1+dy[a]*w;
            if(optimistic[j]&&optimistic[p1]&&optimistic[p2])edges[i][a]={j,p1,p2};
        }
        bfs(fuels,optimistic,lower);compute(levels[0]);seen[start]=1;
    }
    void bfs(const std::vector<int>& starts,const std::vector<char>& mask,std::vector<int>& d){
        d.assign(n,infinity);int head=0,tail=0;
        for(int p:starts)if(mask[p]&&d[p]){d[p]=0;queue[tail++]=p;}
        while(head<tail){int p=queue[head++];for(const Edge& e:edges[p]){
            int j=e.end;if(j<0||!mask[j]||!mask[e.side1]||!mask[e.side2]||d[j]!=infinity)continue;
            d[j]=d[p]+1;queue[tail++]=j;
        }}
    }
    bool shorter(const std::vector<int>& d,const std::vector<int>& targets,int gauge){
        if(gauge<0)return false;
        for(int t:targets)if(d[t]<gauge)return true;
        return false;
    }
    void compute(Bounds& b){
        bfs({start},open,b.start);
        if(previous!=start&&(of>=0||orr>=0))bfs({previous},open,b.previous);
        const auto& old=(previous==start||b.previous.empty())?b.start:b.previous;
        b.valid=!shorter(b.start,fuels,df)&&!shorter(b.start,repairs,dr)&&!shorter(old,fuels,of)&&!shorter(old,repairs,orr);
    }
    void enable_joint(){joint=true;levels.resize(df+3*80+5);bfs(repairs,optimistic,lower_repair);}
    // Complete unmet sensor equalities by explicitly opening another simple path. All paths share the same open mask.
    bool realize(const Bounds& bounds,int level,Result& out){
        const auto& pd=(previous==start||bounds.previous.empty())?bounds.start:bounds.previous;
        int anchor=-1,length=infinity;bool fuel=false;
        auto consider=[&](int s,bool f,int d,const std::vector<int>& from){
            if(d<0||d>=length)return;
            for(int t:(f?fuels:repairs))if(from[t]==d)return;
            anchor=s;length=d;fuel=f;
        };
        consider(start,false,dr,bounds.start);consider(previous,true,of,pd);consider(previous,false,orr,pd);
        if(anchor<0){if(out.certificate.empty())out.certificate=open;return true;}
        if(length>80){out.cut=1;return false;}
        const auto& optimistic_d=fuel?lower:lower_repair;
        if(optimistic_d[anchor]>length)return false;
        std::vector<char> touched(n);touched[anchor]=1;
        return aux(anchor,anchor,0,length,fuel,level,bounds,touched,out);
    }
    bool aux(int anchor,int pos,int depth,int length,bool fuel,int level,const Bounds& parent,std::vector<char>& touched,Result& out){
        const auto& goal=fuel?is_fuel:is_repair;const auto& dist=fuel?lower:lower_repair;
        if(depth==length)return goal[pos]&&realize(parent,level,out);
        if(goal[pos])return false;
        std::array<std::array<int,3>,8> ordered{};int size=0;
        for(int a=0;a<8;++a){const auto& e=edges[pos][a];int tip=e.end;
            if(tip<0||touched[tip]||dist[tip]>length-depth-1)continue;
            ordered[size++]={dist[tip],(!open[tip])+(!open[e.side1])+(!open[e.side2]),a};}
        std::sort(ordered.begin(),ordered.begin()+size);
        for(int i=0;i<size;++i){
            if(out.nodes>=cap){out.cut=1;return false;}
            ++out.nodes;const auto& e=edges[pos][ordered[i][2]];int tip=e.end,opened[3],count=0;
            for(int q:{tip,e.side1,e.side2})if(!open[q]){open[q]=1;opened[count++]=q;}
            const Bounds* b=&parent;if(count){compute(levels[level+1]);b=&levels[level+1];}
            const auto& from=anchor==start?b->start:b->previous;bool found=false;
            if(b->valid&&from[tip]>=depth+1){touched[tip]=1;found=aux(anchor,tip,depth+1,length,fuel,level+1,*b,touched,out);touched[tip]=0;}
            else if(!b->valid)++out.gauges;else ++out.shortcut;
            for(int j=0;j<count;++j)open[opened[j]]=0;
            if(found||out.cut)return found;
        }
        return false;
    }
    void dfs(int pos,int a,int depth,int added,const Bounds& parent,Result& out){
        const auto& e=edges[pos][a];int tip=e.end,remaining=df-depth;
        if(tip<0||lower[tip]>remaining||(is_fuel[tip]&&remaining>0))return;
        if(seen[tip]){++out.loops;return;}
        if(out.nodes>=cap){out.cut=1;return;}
        ++out.nodes;
        int opened[3],count=0;
        for(int cell:{tip,e.side1,e.side2})if(!open[cell]){open[cell]=1;opened[count++]=cell;}
        const Bounds* current=&parent;
        if(count){compute(levels[depth]);current=&levels[depth];}
        const auto& previous_dist=(previous==start||current->previous.empty())?current->start:current->previous;
        if(!current->valid||(of>=0&&previous_dist[tip]<std::abs(of-remaining)))++out.gauges;
        else if(current->start[tip]<depth)++out.shortcut;
        else {
            path.push_back(a);seen[tip]=1;
            if(!remaining){
                if(is_fuel[tip]&&(!joint||realize(*current,depth,out))){++out.paths;int unearthed=added+count;out.minimum=std::min(out.minimum,unearthed);
                    out.maximum=std::max(out.maximum,unearthed);out.mass+=std::exp(-.30*unearthed);
                    if(out.witness.empty())out.witness=path;}
            }else{
                std::array<std::array<int,3>,8> order{};int size=0;
                for(int k=0;k<8;++k){const auto& ee=edges[tip][k];int j=ee.end;if(j<0||lower[j]>remaining-1)continue;
                    order[size++]={lower[j],(!open[j])+(!open[ee.side1])+(!open[ee.side2]),k};}
                std::sort(order.begin(),order.begin()+size);
                for(int k=0;k<size&&out.paths<quota&&!out.cut;++k)dfs(tip,order[k][2],depth+1,added+count,*current,out);
            }
            seen[tip]=0;path.pop_back();
        }
        for(int k=0;k<count;++k)open[opened[k]]=0;
    }
};
}

extern "C" __declspec(dllexport) int geodesics(const char* mem,int w,int h,int pos,int prior,int goal,
    int f,int r,int oldf,int oldr,int cap,int quota,double* out,int* witness){
    if(w<3||h<3||w*h>15000||f<1||f>100||cap<0||quota<1)return 0;
    Search search(mem,w,h,pos,prior,goal,f,r,oldf,oldr,cap,quota);
    std::fill(witness,witness+800,-1);
    for(int a=0;a<8;++a){Result item;
        if(search.levels[0].valid)search.dfs(pos,a,1,0,search.levels[0],item);
        const double values[]={item.paths?1.:(item.cut?2.:0.),double(item.paths),double(item.nodes),double(item.cut),
            double(item.paths?item.minimum:-1),double(item.maximum),item.mass,double(item.shortcut),double(item.gauges),double(item.loops)};
        std::copy(values,values+10,out+a*10);
        std::copy(item.witness.begin(),item.witness.end(),witness+a*100);
    }
    return 1;
}

extern "C" __declspec(dllexport) int geodesic_joint(const char* mem,int w,int h,int pos,int prior,int goal,int f,int r,int of,int orr,
    int cap,int quota,double* out,int* witness,unsigned char* certificates){
    if(w<3||h<3||w*h>15000||f<1||f>100||cap<0||quota<1)return 0;
    Search search(mem,w,h,pos,prior,goal,f,r,of,orr,cap,quota);search.enable_joint();
    std::fill(witness,witness+800,-1);std::fill(certificates,certificates+8*w*h,0);
    for(int a=0;a<8;++a){Result item;if(search.levels[0].valid)search.dfs(pos,a,1,0,search.levels[0],item);
        const double values[]={item.paths?1.:(item.cut?2.:0.),double(item.paths),double(item.nodes),double(item.cut),
            double(item.paths?item.minimum:-1),double(item.maximum),item.mass,double(item.shortcut),double(item.gauges),double(item.loops)};
        std::copy(values,values+10,out+a*10);std::copy(item.witness.begin(),item.witness.end(),witness+a*100);
        std::copy(item.certificate.begin(),item.certificate.end(),certificates+a*w*h);
    }return 1;
}
