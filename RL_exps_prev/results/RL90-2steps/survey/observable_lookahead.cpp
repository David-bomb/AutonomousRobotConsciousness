// Value of the best sequence of actions shared until ordinary measurements distinguish hypotheses.
#include "mixed_worlds.cpp"
#include "station_capacity.h"
#include <memory>

namespace {
struct Hypothesis {
    vector<char> tiles;
    FieldReadings readings;
    ServiceCapacity solver;
    vector<int> window;
    Hypothesis(vector<char> grid,int w,int h,const array<int,5>& sites)
        :tiles(move(grid)),readings(tiles,w,h,sites),solver(readings.b,sites,true),window(w*h) {
        for(int y=1;y<h-1;y++)for(int x=1;x<w-1;x++){
            int p=y*w+x;
            for(int sy=-1;sy<=1;sy++)for(int sx=-1;sx<=1;sx++)
                window[p]=2*window[p]+int(tiles[p+sx+sy*w]=='#');
        }
    }
};
struct Node {int pos,f,h;unsigned mask;};
using Obs=array<int,6>;
struct Lookahead {
    vector<unique_ptr<Hypothesis>> worlds;
    int goal,known_phase;
    Lookahead(int g,int phase):goal(g),known_phase(phase){}
    int bit_phase(int bit,int depth)const{return ((known_phase<0?bit%2:known_phase)+depth)%2;}
    int world(int bit)const{return known_phase<0?bit/2:bit;}
    int bits()const{return static_cast<int>(worlds.size())*(known_phase<0?2:1);}
    unsigned all()const{return bits()==32?~0u:(1u<<bits())-1;}

    int count(unsigned mask)const{
        int n=0;
        while(mask){mask &= mask-1;n++;}
        return n;
    }
    int action(Node root,int a,int depth,int horizon){
        map<Obs,unsigned> groups;
        int completed=0;
        for(int bit=0;bit<bits();bit++)if(root.mask & (1u<<bit)){
            const auto& w=*worlds[world(bit)];
            int phase=bit_phase(bit,depth);
            int q=w.readings.b.known[root.pos][a];
            bool moved=q>=0;if(!moved)q=root.pos;
            if(q==goal){completed++;continue;}
            int site=w.solver.marks[q];
            int f=moved&&site>=0&&site<2?100:root.f-1;
            int h=moved&&site>=2&&site<4?100:root.h-phase;
            if(!w.solver.feasible(q,f,h,1-phase))continue;
            if(depth+1==horizon){completed++;continue;}
            groups[{q,f,h,w.window[q],w.readings.f[q],w.readings.r[q]}]|=1u<<bit;
        }
        for(const auto& item:groups){
            auto obs=item.first;unsigned mask=item.second;int ub=count(mask);
            if(ub==1){completed++;continue;}
            Node child{obs[0],obs[1],obs[2],mask};int best=0;bool tried_wall=false;
            int first=0;while(!(mask & (1u<<first)))first++;
            const auto& moves=worlds[world(first)]->readings.b.known[child.pos];
            for(int next=0;next<8 && best<ub;next++){
                if(moves[next]<0){if(tried_wall)continue;tried_wall=true;}
                best=max(best,action(child,next,depth+1,horizon));
            }
            completed+=best;
        }
        return completed;
    }
    void values(int p,int f,int h,int* out){
        Node root{p,f,h,all()};int j=0;
        for(int horizon:{1,4,8}){
            for(int a=0;a<8;a++)out[8*j+a]=action(root,a,0,horizon);
            j++;
        }
    }
};
}

extern "C" __declspec(dllexport) int look_known(const char* layouts,int n,int w,int h,const int* points,
        int p,int fuel,int hp,int phase,int* out){
    if(n<1 || n>16 || phase< -1 || phase>1)return -1;
    array<int,5> sites;
    copy(points,points+5,sites.begin());
    Lookahead search(sites[4],phase);
    for(int k=0;k<n;k++)search.worlds.push_back(make_unique<Hypothesis>(
        vector<char>(layouts+k*w*h,layouts+(k+1)*w*h),w,h,sites));
    search.values(p,fuel,hp,out);return 1;
}

extern "C" __declspec(dllexport) int look_public(const char* memory,int w,int h,int p,int prev,int goal,
        int fd,int rd,int pf,int pr,int fuel,int hp,int attempts,unsigned seed,int* out,int* stats){
    fill(stats,stats+7,0);fill(out,out+24,0);
    OriginEvidence origin(memory,w,h,p,goal,fuel,hp);
    const auto& sites=origin.site;
    vector<char> partial(memory,memory+w*h);partial[goal]='B';
    Board known(partial.data(),w,h);vector<int> mask;
    auto now_dist=known.dist(p,&mask),old_dist=known.dist(prev);
    int now[]={fd,rd},old[]={pf,pr};array<vector<Witness>,2> paths;array<vector<double>,2> mass;
    for(int s=0;s<2;s++){
        auto to=known.dist(sites[2*s]),other=known.dist(sites[2*s+1]);
        for(int j=0;j<w*h;j++)to[j]=min(to[j],other[j]);
        paths[s]=witnesses(known,p,prev,s,sites.data(),now,old,now_dist,old_dist,mask,to);
        double total=0;
        for(const auto& path:paths[s]){total+=path.mass;mass[s].push_back(total);}
    }
    unordered_set<uint64_t> seen;mt19937 gen(seed);
    Lookahead search(goal,-1);
    for(int t=0;t<attempts && stats[2]<16;t++){
        stats[0]++;vector<char> fixed=partial,layout;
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
        search.worlds.push_back(make_unique<Hypothesis>(move(layout),w,h,sites));
    }
    if(stats[2])search.values(p,fuel,hp,out);
    return 1;
}
