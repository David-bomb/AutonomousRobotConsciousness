// Training target: can a full route tolerate extra probes at as-yet unresolved junctions?
#include "paths.cpp"
#include <memory>
#include <string>
namespace {
struct World {
    string map;int w,h;Board full;array<int,5> site;array<vector<int>,5> distance,order;
    World(const char* m,int width,int height):map(m),w(width),h(height),full(map.c_str(),w,h){
        int f=0,r=2;
        for(int p=0;p<w*h;++p){
            if(m[p]=='F')site[f++]=p;if(m[p]=='R')site[r++]=p;if(m[p]=='B')site[4]=p;
        }
        for(int t=0;t<5;++t){
            distance[t]=full.dist(site[t]);auto& sequence=order[t];
            for(int p=0;p<w*h;++p)if(distance[t][p]<inf)sequence.push_back(p);
            stable_sort(sequence.begin(),sequence.end(),[&](int a,int b){return distance[t][a]<distance[t][b];});
        }
    }
    array<vector<double>,5> ambiguity(const Board& observed) const {
        array<vector<double>,5> total;
        for(int t=0;t<5;++t){
            auto& extra=total[t];extra.assign(w*h,0.);
            auto made=observed.dist(site[t]);const auto& d=distance[t];int goal=site[t];
            for(int p:order[t]){
                if(!d[p]||made[p]==d[p])continue;
                int down=0,degree=0,convincing=0;double future=1.e6;
                int direct=abs(p%w-goal%w)+abs(p/w-goal/w);
                for(int v:full.known[p])if(v>=0){
                    ++degree;
                    if(d[v]<d[p]){++down;future=min(future,extra[v]);}
                    else if(abs(v%w-goal%w)+abs(v/w-goal/w)<=direct)++convincing;
                }
                // An incoming corridor edge can be excluded by its measured distance change.
                int wrong=max(0,degree-down-1);
                double risk=wrong?min(2.,(.48*wrong+.36*min(wrong,convincing))/max(1,down)):0.;
                extra[p]=future+risk;
            }
        }
        return total;
    }
};
struct Stop{int site,elapsed,fuel,life;};
int remaining(const World& world,const array<vector<double>,5>& add,int p,int fuel,int life,double scale){
    if(p==world.site[4])return 0;
    if(min(fuel,life)<=0)return inf;
    vector<Stop> todo{{-1,0,fuel,life}};
    array<vector<Stop>,4> seen;
    int shortest=inf;
    for(size_t j=0;j<todo.size();++j){
        Stop s=todo[j];int at=s.site<0?p:world.site[s.site];
        for(int t=0;t<5;++t){
            int steps=world.distance[t][at]+int(round(scale*add[t][at]));
            if(!steps || steps>min(s.fuel,s.life) || s.elapsed+steps>=shortest)continue;
            if(t==4){shortest=s.elapsed+steps;continue;}
            Stop k{t,s.elapsed+steps,t<2?100:s.fuel-steps,t>=2?199:s.life-steps};
            if(min(k.fuel,k.life)<=0)continue;
            auto& labels=seen[t];
            if(any_of(labels.begin(),labels.end(),[&](auto& a){return a.elapsed<=k.elapsed&&a.fuel>=k.fuel&&a.life>=k.life;}))continue;
            labels.erase(remove_if(labels.begin(),labels.end(),[&](auto& a){return k.elapsed<=a.elapsed&&k.fuel>=a.fuel&&k.life>=a.life;}),labels.end());
            labels.push_back(k);todo.push_back(k);
        }
    }
    return shortest;
}
}
extern "C" __declspec(dllexport) void risk_labels(const char* truth,const char* visible,int w,int h,int p,int fuel,int hp,int phase,int* out){
    static unique_ptr<World> world;
    if(!world||world->map!=truth||world->w!=w||world->h!=h)world=make_unique<World>(truth,w,h);
    Board seen(visible,w,h);auto extra=world->ambiguity(seen);
    double scales[]={0.,.75,1.5,2.5,4.};
    for(int a=0;a<8;++a)for(int k=0;k<5;++k){
        int v=world->full.known[p][a];int value=inf;
        if(v>=0){
            int f=truth[v]=='F'?100:fuel-1,hleft=truth[v]=='R'?199:2*hp-phase-1;
            value=min(inf,1+remaining(*world,extra,v,f,hleft,scales[k]));
        }
        out[a*5+k]=value;
    }
}
