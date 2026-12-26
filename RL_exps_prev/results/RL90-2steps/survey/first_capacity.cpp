#include "mixed_worlds.cpp"
#include "station_capacity.h"
#include "first_capacity.h"
extern "C" __declspec(dllexport) int before_fuel(const char* grid,int w,int h,const int* sites,
            const int* query,int count,int maximum,unsigned char* out){
    Board b(grid,w,h);array<int,5> marks;copy(sites,sites+5,marks.begin());
    ServiceCapacity base(b,marks,true,maximum);FuelRequired first(base);
    for(int i=0;i<count;i++){
        const int* s=query+i*4;auto v=out+i*9;
        v[0]=first.feasible(s[0],s[1],s[2],s[3]);
        for(int a=0;a<8;a++)v[1+a]=first.after(s[0],a,s[1],s[2],s[3]);
    }
    return 1;
}

extern "C" __declspec(dllexport) int paired_before_fuel(const char* memory,int w,int h,int p,int prev,
        int goal,int fd,int rd,int pf,int pr,int fuel,int health,int attempts,unsigned seed,double* votes,int* stats){
    fill(votes,votes+18,0.);fill(stats,stats+3,0);
    OriginEvidence e(memory,w,h,p,goal,fuel,health);const auto& sites=e.site;
    vector<char> partial(memory,memory+w*h);partial[goal]='B';
    Board known(partial.data(),w,h);
    vector<int> mask;auto from=known.dist(p,&mask),before=known.dist(prev);
    int now[]={fd,rd},old[]={pf,pr};
    array<vector<Witness>,2> paths;array<vector<double>,2> mass;
    for(int s=0;s<2;s++){
        auto to=known.dist(sites[2*s]),other=known.dist(sites[2*s+1]);
        for(int j=0;j<w*h;j++)to[j]=min(to[j],other[j]);
        paths[s]=witnesses(known,p,prev,s,sites.data(),now,old,from,before,mask,to);
        double total=0;
        for(const auto& path:paths[s]){total+=path.mass;mass[s].push_back(total);}
    }
    unordered_set<uint64_t> seen;mt19937 gen(seed);
    for(int t=0;t<attempts && stats[2]<16;t++){
        stats[0]++;vector<char> fixed=partial,layout;
        for(int s=0;s<2;s++)if(!paths[s].empty()){
            double x=generate_canonical<double,32>(gen)*mass[s].back();
            auto j=lower_bound(mass[s].begin(),mass[s].end(),x)-mass[s].begin();
            reveal(fixed,w,paths[s][j]);
        }
        int style=t%4;
        if(!completion(fixed,w,h,goal,gen,style==1,layout))continue;
        decorate(layout,fixed,w,h,gen,style);uint64_t key=1469598103934665603ULL;
        for(int j=0;j<w*h;j++){
            if(partial[j]!='?' && (partial[j]=='#')!=(layout[j]=='#'))return -1;
            key^=uint64_t(layout[j]=='#');key*=1099511628211ULL;
        }
        if(!seen.insert(key).second)continue;
        stats[1]++;FieldReadings f(layout,w,h,sites);
        if(f.f[p]!=fd || f.r[p]!=rd || (pf>=0 && f.f[prev]!=pf) || (pr>=0 && f.r[prev]!=pr))continue;
        stats[2]++;ServiceCapacity all(f.b,sites,true);FuelRequired first(all);
        for(int phase=0;phase<2;phase++)for(int mode=0;mode<2;mode++){
            array<bool,8> ok{};
            for(int a=0;a<8;a++)if(f.b.known[p][a]>=0)
                ok[a]=mode?first.after(p,a,fuel,health,phase):all.after(p,a,fuel,health,phase);
            if(find(ok.begin(),ok.end(),true)==ok.end())continue;
            votes[mode*9]++;for(int a=0;a<8;a++)votes[mode*9+1+a]+=ok[a];
        }
    }
    return 1;
}
