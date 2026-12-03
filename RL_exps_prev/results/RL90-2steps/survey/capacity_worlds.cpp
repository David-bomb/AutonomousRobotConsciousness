// Gauge-consistent completions evaluated for the whole chain of services to the exit.
#include "mixed_worlds.cpp"
#include "station_capacity.h"

namespace {
const int deductions[]={0,2,4,8,16,32};

void capacity_votes(const Board& board,const array<int,5>& sites,int p,int fuel,int health,double* votes){
    ServiceCapacity solver(board,sites,true);
    for(int phase=0;phase<2;phase++)for(int k=0;k<6;k++){
        int delay=deductions[k];
        array<bool,8> feasible{};
        for(int a=0;a<8;a++)if(board.known[p][a]>=0)
            feasible[a]=solver.after(p,a,fuel-delay,health-delay/2,phase);
        if(find(feasible.begin(),feasible.end(),true)==feasible.end())continue;
        votes[k*9]++;
        for(int a=0;a<8;a++)votes[k*9+1+a]+=feasible[a];
    }
}
}

extern "C" __declspec(dllexport) int capacity_full(const char* memory,int w,int h,int p,int goal,
        int fuel,int health,double* votes){
    fill(votes,votes+54,0.);
    OriginEvidence evidence(memory,w,h,p,goal,fuel,health);
    Board board(memory,w,h);
    capacity_votes(board,evidence.site,p,fuel,health,votes);
    return 1;
}

extern "C" __declspec(dllexport) int capacity_worlds(const char* memory,int w,int h,int p,int prev,
        int goal,int fd,int rd,int pf,int pr,int fuel,int health,int attempts,unsigned seed,double* votes,int* stats){
    fill(votes,votes+54,0.);fill(stats,stats+7,0);
    OriginEvidence evidence(memory,w,h,p,goal,fuel,health);
    const auto& sites=evidence.site;
    vector<char> partial(memory,memory+w*h);partial[goal]='B';
    Board known(partial.data(),w,h);
    vector<int> mask;auto now_dist=known.dist(p,&mask),old_dist=known.dist(prev);
    int now[]={fd,rd},old[]={pf,pr};
    array<vector<Witness>,2> paths;array<vector<double>,2> mass;
    for(int s=0;s<2;s++){
        auto to=known.dist(sites[2*s]),other=known.dist(sites[2*s+1]);
        for(int j=0;j<w*h;j++)to[j]=min(to[j],other[j]);
        paths[s]=witnesses(known,p,prev,s,sites.data(),now,old,now_dist,old_dist,mask,to);
        double total=0;
        for(const auto& path:paths[s]){total+=path.mass;mass[s].push_back(total);}
    }
    unordered_set<uint64_t> seen;mt19937 gen(seed);
    for(int t=0;t<attempts && stats[2]<16;t++){
        stats[0]++;
        vector<char> fixed=partial,layout;
        for(int s=0;s<2;s++)if(!paths[s].empty()){
            double x=generate_canonical<double,32>(gen)*mass[s].back();
            auto j=lower_bound(mass[s].begin(),mass[s].end(),x)-mass[s].begin();
            reveal(fixed,w,paths[s][j]);
        }
        int style=t%4;
        if(!completion(fixed,w,h,goal,gen,style==1,layout))continue;
        decorate(layout,fixed,w,h,gen,style);
        uint64_t key=1469598103934665603ULL;
        for(int j=0;j<w*h;j++){
            if(partial[j]!='?' && (partial[j]=='#')!=(layout[j]=='#'))return -1;
            key^=uint64_t(layout[j]=='#');key*=1099511628211ULL;
        }
        if(!seen.insert(key).second)continue;
        stats[1]++;
        FieldReadings f(layout,w,h,sites);
        if(f.f[p]!=fd || f.r[p]!=rd || (pf>=0 && f.f[prev]!=pf) || (pr>=0 && f.r[prev]!=pr))continue;
        stats[2]++;stats[3+style]++;
        capacity_votes(f.b,sites,p,fuel,health,votes);
    }
    return 1;
}
