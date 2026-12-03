// Compare exactly the same hypothetical trees before and after inverse-generator filtering.
#include "origin_witness.cpp"

extern "C" __declspec(dllexport) int origin_samples(const char* memory,int w,int h,int pos,int prev,int goal,
        int fd,int rd,int pf,int pr,int fuel,int health,int count,unsigned seed,double* out,int* stats) {
    fill(out,out+72,0.);fill(stats,stats+4,0);
    if(w<5||h<5||count<4)return 0;
    GaugeTree scene{w,h,pos,prev,goal,fd,rd,pf,pr,{-w,1,w,-1},{},vector<char>(memory,memory+w*h)};
    scene.partial[goal]='B';
    OriginEvidence evidence(memory,w,h,pos,goal,fuel,health);
    scene.marker=evidence.site;
    if(!scene.compatible())return 0;
    mt19937 independent(seed),rng(seed+28913);
    unordered_set<uint64_t> seen;
    vector<char> grid;
    auto record=[&](const GaugeTree::Paths& s) {
        stats[0]++;
        if(s.error)return;
        uint64_t key=1469598103934665603ULL;
        for(int p:scene.doors){key^=uint64_t(grid[p]=='#');key*=1099511628211ULL;}
        if(!seen.insert(key).second)return;
        stats[1]++;
        int witnesses=evidence.matches(grid);
        if(witnesses){stats[2]++;stats[3]+=witnesses;}
        double weights[]={1.,double(witnesses>0),min(8.,sqrt(double(witnesses)))};
        for(int a=0;a<4;a++)if(grid[pos+scene.shift[a]]!='#'){
            int next=scene.gauge(s,0,a);
            for(int k=0;k<3;k++){
                double* q=out+k*24+a*3;
                q[0]+=weights[k];q[1]+=weights[k]*(next<fd);q[2]+=weights[k]*(next==fd);
            }
        }
    };
    for(int i=0;i<count;i++){
        if(!scene.draw(independent,i,grid))return 0;
        record(scene.inspect(grid));
    }
    for(int chain=0;chain<4;chain++){
        if(!scene.draw(rng,chain,grid))return 0;
        auto current=scene.inspect(grid);record(current);
        int n=count/4+(chain<count%4);
        for(int i=1;i<n;i++){
            int open=-1,close=-1;
            if(!scene.propose(grid,current,rng,open,close)){record(current);continue;}
            grid[open]='.';grid[close]='#';
            auto proposed=scene.inspect(grid);record(proposed);
            double temp=chain%2==0?(i<n/3?1.8:.45):(i%24<5?2.8:.8);
            if(proposed.error<=current.error||generate_canonical<double,32>(rng)<exp((current.error-proposed.error)/temp))
                current=move(proposed);
            else{grid[open]='#';grid[close]='.';}
        }
    }
    for(int k=0;k<3;k++)for(int a=0;a<8;a++){
        double* q=out+k*24+a*3;
        if(q[0]){q[1]/=q[0];q[2]/=q[0];}
    }
    return 1;
}
