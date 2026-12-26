// Integrate the latent training-generator start and service pair directly over
// possible lengths of the first exterior route to the goal. No start is retained.
#include "portal.cpp"
namespace {
struct Range {int low,high,direct,margin;};
const Range ranges[]={{9,13,28,7},{11,14,38,5},{13,17,48,3},{15,18,58,1}};
struct Gate {
    int point;double length;array<double,101> evidence{};
};
struct Family {
    Portal map;vector<Gate> gates;
    Family(const char* m,int w,int h,int goal,int pos):map(m,w,h,goal,pos){
        auto& b=map.b;
        vector<int> starts;
        for(int y=1;y<h-1;y++)for(int x=1;x<w-1;x++){
            int a=y*w+x;if(m[a]!='.'||!map.core[a])continue;
            bool complete=true;for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++)complete&=m[a+j*w+i]!='?';
            if(complete)starts.push_back(a);
        }
        for(int p:b.fringe){
            double prior=map.through[1][0][p]*.5;
            if(prior>=98||!map.core[p])continue;
            Field road,first;b.from(p,road,first);array<double,102> diff{};
            for(int f=1;f<5;f++)for(int s=1;s<5;s++){
                if((f<3)==(s<3)||!map.core[b.sites[f]]||!map.core[b.sites[s]])continue;
                int middle=b.known[f][b.sites[s]],df=road[b.sites[f]],ds=road[b.sites[s]];
                if(middle<4||middle>43)continue;
                for(int a:starts){
                    int early=b.known[f][a],aq=road[a];if(early<4||early>27||early+df<aq+2)continue;
                    if(early+middle>=99)continue;
                    bool valid=true;
                    for(int j=1;j<5;j++)if(j!=f&&j!=s&&map.core[b.sites[j]])
                        valid&=b.known[j][a]>=4 && b.known[j][a]+road[b.sites[j]]>aq;
                    if(!valid)continue;
                    for(auto tier:ranges){
                        if(w/2<tier.low||w/2>tier.high||h/2<tier.low||h/2>tier.high)continue;
                        int lo=max({1,2*early-aq,tier.direct-aq,early+middle+tier.margin+1-aq});
                        int hi=min({99-middle-ds,93-ds,tier.direct+26-aq,99});
                        if(lo<=hi&&early+middle+tier.margin<100){diff[lo]++;diff[hi+1]--;}
                    }
                }
            }
            Gate g;g.point=p;g.length=prior;
            double value=0.;for(int d=0;d<=100;d++){value+=diff[d];g.evidence[d]=value;}
            gates.push_back(g);
        }
    }
};
}
extern "C" __declspec(dllexport) void exit_support(const char*m,int w,int h,int pos,int goal,int fuel,int health,double* out){
    static unique_ptr<Family> cache;
    if(!cache||cache->map.b.map!=m||cache->map.b.w!=w||cache->map.b.h!=h||cache->map.b.sites[0]!=goal||!cache->map.core[pos])
        cache=make_unique<Family>(m,w,h,goal,pos);
    auto& b=cache->map.b;Field reach,first;b.from(pos,reach,first);
    vector<Stop> stops{{-1,0,fuel,2*health-1,0}};array<vector<Stop>,5> accepted;
    for(size_t i=0;i<stops.size();i++){
        auto s=stops[i];auto& ds=s.index<0?reach:b.known[s.index];
        for(int j=1;j<5;j++){
            int p=b.sites[j],d=ds[p];if(!d||d>min(s.fuel,s.health))continue;
            Stop next{j,s.time+d,j<3?100:s.fuel-d,j<3?s.health-d:199,s.index<0?first[p]:s.first};
            if(min(next.fuel,next.health)<=0||any_of(accepted[j].begin(),accepted[j].end(),[&](auto t){return dominates(t,next);} ))continue;
            auto& seen=accepted[j];seen.erase(remove_if(seen.begin(),seen.end(),[&](auto t){return dominates(next,t);}),seen.end());
            seen.push_back(next);stops.push_back(next);
        }
    }
    array<Best,12> best;
    for(auto& g:cache->gates){
        int optim=cache->map.through[0][0][g.point];array<array<double,101>,3> cdf{};
        for(int z=0;z<3;z++){
            double center=g.length*(1.30+.60*z),spread=3.+g.length*(.37+.15*z);
            for(int l=1;l<=100;l++){
                double mass=0.;
                if(l>=optim)mass=exp(-abs(l-center)/spread)*g.evidence[l]/spread;
                cdf[z][l]=cdf[z][l-1]+mass;
            }
        }
        for(auto s:stops){
            auto& ds=s.index<0?reach:b.known[s.index];int d=ds[g.point],m=s.index<0?first[g.point]:s.first;
            int remaining=min(s.fuel,s.health)-d;if(!m||remaining<optim)continue;
            for(int z=0;z<3;z++){
                double mass=cdf[z][min(remaining,100)],total=cdf[z][100];if(mass<1.e-9)continue;
                double finish=mass/total,travel=s.time+d;
                for(int k=0;k<4;k++){
                    double prior=log(mass+1.)*(k==1?.4:k==3?.18:1.);
                    double duration=travel/(k==2?70.:420.),distance=g.length/(k==1?8.:k==3?13.:38.);
                    double merit=prior+log(finish+.00001)*(k==3?3.:1.5)-distance-duration;
                    best[3*k+z].offer(-merit,m);
                }
            }
        }
    }
    for(int a=0;a<8;a++)for(int j=0;j<12;j++)out[12*a+j]=(best[j].mask>>a)&1;
}
