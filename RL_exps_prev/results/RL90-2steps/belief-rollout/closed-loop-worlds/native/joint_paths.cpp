// Sample two empirical geodesics jointly. Opening both witness paths can contradict the other gauge.
#include "paths.cpp"
#include <numeric>
namespace {
struct Witness {
    int portal, prefix, mask, orient, remaining;
    Path tail;
    double mass;
};
vector<Witness> witnesses(const Board& b,int pos,int old,int target,const int* sites,const int* now,const int* prev,
                          const vector<int>& from,const vector<int>& before,const vector<int>& first,
                          const vector<int>& to){
    vector<Witness> result;int dist=now[target];
    for(int s=0;s<2;++s){
        int end=sites[2*target+s];
        if(from[end]==dist&&dist>0)
            result.push_back({end,dist,first[end],0,0,{},3.});
        for(int u=0;u<b.w*b.h;++u){
            int prefix=from[u],rem=dist-prefix;
            if(prefix==0||rem<=0||rem>=D||(prev[target]>=0&&before[u]+rem<prev[target]))continue;
            bool border=false;
            for(int a=0;a<8;++a){
                int v=u+dx[a]+dy[a]*b.w;
                if(b.inside(v)&&b.m[v]!='#'&&b.known[u][a]<0){border=true;break;}
            }
            if(!border)continue;
            const int xe=end%b.w-u%b.w,ye=end/b.w-u/b.w;
            if(max(abs(xe),abs(ye))>rem)continue;
            auto ori=align(u%b.w,u/b.w,xe,ye,rem);
            auto g=bank.find(ori.key);if(g==bank.end())continue;
            // Each different shape contributes its observed training frequency.
            const double mass=double(g->second.seen)/(600.*350.*g->second.paths.size());
            for(const auto& path:g->second.paths){
                int p=u;bool ok=true;
                for(int j=0;j<rem;++j){
                    int a=inverse[ori.t][path.get(j)],v=p+dx[a]+dy[a]*b.w;
                    if((!j&&b.known[u][a]>=0)||!b.inside(v)||b.m[v]=='#'||b.m[p+dx[a]]=='#'||
                       b.m[p+dy[a]*b.w]=='#'||from[v]<prefix+j+1||to[v]<rem-j-1||
                       (prev[target]>=0&&before[v]+rem-j-1<prev[target])){ok=false;break;}
                    p=v;
                }
                if(ok)result.push_back({u,prefix,first[u],ori.t,rem,path,mass});
            }
        }
    }
    return result;
}
void reveal(vector<char>& temp,int w,const Witness& item){
    int u=item.portal;
    for(int j=0;j<item.remaining;++j){
        int a=inverse[item.orient][item.tail.get(j)],x=u+dx[a],y=u+dy[a]*w,v=x+dy[a]*w;
        for(int p:{x,y,v})if(temp[p]=='?')temp[p]='.';
        u=v;
    }
}
}
extern "C" __declspec(dllexport) void coupled(const char* grid,int w,int h,int pos,int previous,const int* sites,
    const int* now,const int* old,int fuel,int health,int draws,double* out){
    using namespace std;
    fill(out,out+8*2*6,0.);if(min(now[0],now[1])<=0)return;
    Board board(grid,w,h);vector<int> first;
    auto from=board.dist(pos,&first),before=board.dist(previous);
    array<vector<Witness>,2> samples;
    array<vector<double>,2> cumulative;
    for(int s=0;s<2;++s){
        auto to=board.dist(sites[2*s]),other=board.dist(sites[2*s+1]);
        for(size_t u=0;u<to.size();++u)to[u]=min(to[u],other[u]);
        samples[s]=witnesses(board,pos,previous,s,sites,now,old,from,before,first,to);
        double sum=0.;
        for(auto& v:samples[s]){
            sum+=v.mass;cumulative[s].push_back(sum);
            for(int a=0;a<8;++a)if(v.mask&(1<<a))out[(a*2+s)*6]+=v.mass;
        }
    }
    if(samples[0].empty()||samples[1].empty())return;
    mt19937 local(63039);
    for(int iter=0;iter<draws;++iter){
        vector<char> temp(grid,grid+w*h);
        for(int s=0;s<2;++s){
            double ticket=generate_canonical<double,32>(local)*cumulative[s].back();
            size_t k=lower_bound(cumulative[s].begin(),cumulative[s].end(),ticket)-cumulative[s].begin();
            reveal(temp,w,samples[s][k]);
        }
        Board partial(temp.data(),w,h);vector<int> mask;
        auto d=partial.dist(pos,&mask),prev=partial.dist(previous);
        bool feasible=true;
        int tight=0,targets[2]{};
        for(int s=0;s<2;++s){
            int u=sites[2*s],v=sites[2*s+1];targets[s]=d[u]<=d[v]?u:v;
            if(min(d[u],d[v])!=now[s]||(old[s]>=0&&min(prev[u],prev[v])<old[s]))feasible=false;
            if(min(prev[u],prev[v])==old[s])++tight;
        }
        if(!feasible)continue;
        int leg=partial.dist(targets[0])[targets[1]];
        bool order[2]={now[0]<=fuel&&now[0]+leg<=2*health-1&&leg<=100,
                       now[1]<=2*health-1&&now[1]+leg<=fuel&&leg<=199};
        for(int s=0;s<2;++s){
            int m=0;
            for(int j=0;j<2;++j)if(d[sites[2*s+j]]==now[s])m|=mask[sites[2*s+j]];
            for(int a=0;a<8;++a)if(m&(1<<a)){
                double* f=out+(a*2+s)*6;
                f[1]+=1;f[2]+=tight==2;f[3]+=order[s];f[4]+=order[s]&&!order[1-s];
                f[5]+=order[s]?1./(1.+.05*leg):0.;
            }
        }
    }
}
