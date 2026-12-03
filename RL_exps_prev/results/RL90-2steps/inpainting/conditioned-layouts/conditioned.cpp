// The public path witnesses and the tested full-chain solver use the original eight-move maze physics.
#include "mixed_worlds.cpp"
#include "station_capacity.h"
#include <cstring>
#include <queue>

namespace {
vector<float> partial_table,complete_table,densities;
const int cx12[]={-1,-1,0,1,2,2,0,1,-2,0,3,0};
const int cy12[]={0,1,-1,-1,0,1,2,2,0,-2,0,3};
const int tx4[]={0,1,0,1},ty4[]={0,0,1,1};
const int delay6[]={0,2,4,8,16,32};
double uniform01(mt19937& rng){return generate_canonical<double,32>(rng);}

int cell_value(const vector<char>& m,int x,int y,int w,int h){
    if(x<=0||y<=0||x>=w-1||y>=h-1)return 0;
    char c=m[y*w+x];return c=='?'?2:c=='#'?0:1;
}

void draw_tile(vector<char>& out,const vector<char>& fixed,int x,int y,int w,int h,int spec,int mode,bool refine,mt19937& rng){
    int keep=0,truth=0;
    for(int b=0;b<4;b++){
        int v=cell_value(fixed,x+tx4[b],y+ty4[b],w,h);
        if(v!=2){keep|=1<<b;truth|=v<<b;}
    }
    if(keep==15)return;
    const vector<char>& context=mode==1?fixed:out;int code=0;
    const float* probabilities=nullptr;
    if(refine){
        for(int j=0;j<12;j++)code|=(cell_value(context,x+cx12[j],y+cy12[j],w,h)==1)<<j;
        probabilities=&complete_table[(spec*4096+code)*16];
    }else{
        int pw=1;
        for(int j=0;j<8;j++){code+=pw*cell_value(context,x+cx12[j],y+cy12[j],w,h);pw*=3;}
        probabilities=&partial_table[(spec*6561+code)*16];
    }
    double total=0,per_bit[4]={};int drawn=truth;
    for(int k=0;k<16;k++)if((k&keep)==truth){
        total+=probabilities[k];if(mode==1)for(int b=0;b<4;b++)if(k&(1<<b))per_bit[b]+=probabilities[k];
    }
    if(mode==1){
        for(int b=0;b<4;b++)if(!(keep&(1<<b))&&uniform01(rng)*total<per_bit[b])drawn|=1<<b;
    }else{
        double z=uniform01(rng)*total;
        for(int k=0;k<16;k++)if((k&keep)==truth){drawn=k;z-=probabilities[k];if(z<=0)break;}
    }
    for(int b=0;b<4;b++)if(!(keep&(1<<b)))out[(y+ty4[b])*w+x+tx4[b]]=(drawn&(1<<b))?'.':'#';
}

// Complete the odd-lattice spanning tree while preserving every observed or witness-imposed door.
// Both learned samplers share this projection, including the sampled door-surplus distribution.
bool connect_layout(vector<char>& grid,const vector<char>& fixed,int w,int h,double density,mt19937& rng){
    Sets groups(w*h);vector<int> fav,other;int rooms=0,used=0;
    auto pin=[&](int p){return fixed[p]!='?'&&fixed[p]!='#';};
    for(int y=1;y<h-1;y++)for(int x=1;x<w-1;x++){
        int p=y*w+x;
        if((x&1)&&(y&1)){if(fixed[p]=='#')return false;grid[p]='.';rooms++;}
        if((x&1)!=(y&1)){
            if(fixed[p]=='#'){grid[p]='#';continue;}
            int d=(x&1)?w:1;
            if(pin(p)){groups.join(p-d,p+d);grid[p]='.';used++;}
            else{(grid[p]=='#'?other:fav).push_back(p);grid[p]='#';}
        }
    }
    shuffle(fav.begin(),fav.end(),rng);shuffle(other.begin(),other.end(),rng);fav.insert(fav.end(),other.begin(),other.end());
    for(int p:fav){int d=(p%w&1)?w:1;if(groups.join(p-d,p+d)){grid[p]='.';used++;}}
    int root=groups.root(w+1);
    for(int y=1;y<h-1;y+=2)for(int x=1;x<w-1;x+=2)if(groups.root(y*w+x)!=root)return false;
    int target=max(rooms-1,rooms-1+int(round(density*rooms)));
    for(int p:fav)if(used<target&&grid[p]=='#'){grid[p]='.';used++;}
    for(int y=2;y<h-1;y+=2)for(int x=2;x<w-1;x+=2){
        int p=y*w+x;if(grid[p]=='#')continue;
        if(grid[p-1]!='#'||grid[p+1]!='#'||grid[p-w]!='#'||grid[p+w]!='#')continue;
        if(!pin(p)){grid[p]='#';continue;}
        vector<int> choices;for(int d:{-1,1,-w,w})if(fixed[p+d]=='?')choices.push_back(p+d);
        if(choices.empty())return false;grid[choices[rng()%choices.size()]]='.';
    }
    return true;
}

bool sample_learned(const vector<char>& fixed,int w,int h,int spec,int mode,double density,mt19937& rng,vector<char>& grid){
    grid=fixed;vector<int> tiles;
    for(int y=0;y<h;y++)for(int x=0;x<w;x++)if(!x||!y||x==w-1||y==h-1)grid[y*w+x]='#';
    for(int y=1;y<h-1;y+=2)for(int x=1;x<w-1;x+=2)tiles.push_back(y*w+x);
    shuffle(tiles.begin(),tiles.end(),rng);
    for(int p:tiles)draw_tile(grid,fixed,p%w,p/w,w,h,spec,mode,false,rng);
    if(mode==0){
        shuffle(tiles.begin(),tiles.end(),rng);
        for(int p:tiles)draw_tile(grid,fixed,p%w,p/w,w,h,spec,mode,true,rng);
    }
    return connect_layout(grid,fixed,w,h,density,rng);
}

int fastest(const ServiceCapacity& chain,int p,int f,int h,int phase){
    if(p==chain.sites[4])return 0;
    if(min(f,h)<=0||!chain.feasible(p,f,h,phase))return inf;
    using Node=array<int,5>; // elapsed, location, fuel, health, wear phase
    priority_queue<Node,vector<Node>,greater<Node>> queue;queue.push({0,p,f,h,phase});
    array<vector<pair<int,int>>,8> fronts;int answer=inf;
    while(!queue.empty()){
        auto [time,loc,fuel,health,wear]=queue.top();queue.pop();if(time>=answer)break;
        for(int j=0;j<5;j++)for(int parity=0;parity<2;parity++){
            int d=chain.legs[j][loc][parity];
            if(d>min(fuel,2*health-wear)||time+d>=answer)continue;
            if(j==4){answer=time+d;continue;}
            int after=(wear+d)%2,nf=j<2?chain.capacity:fuel-d,nh=j<2?health-(wear+d)/2:chain.capacity;
            int reserve=j<2?nh:nf;
            if(reserve<chain.need[j][after])continue;
            auto& edges=fronts[j*2+after];bool dominated=false;
            for(auto [used,remaining]:edges)if(used<=time+d&&remaining>=reserve){dominated=true;break;}
            if(dominated)continue;
            edges.erase(remove_if(edges.begin(),edges.end(),[&](auto z){return z.first>=time+d&&z.second<=reserve;}),edges.end());
            edges.push_back({time+d,reserve});queue.push({time+d,chain.sites[j],nf,nh,after});
        }
    }
    return answer;
}

int first_time(const ServiceCapacity& chain,int p,int a,int f,int h,int phase){
    int q=chain.board.known[p][a];if(q<0)return inf;
    int j=chain.marks[q];int nf=j>=0&&j<2?chain.capacity:f-1,nh=j>=2&&j<4?chain.capacity:h-phase;
    int rest=fastest(chain,q,nf,nh,1-phase);return rest==inf?inf:1+rest;
}

void chain_votes(const Board& board,const array<int,5>& sites,int p,int fuel,int hp,bool start,double* vote,int* stats){
    ServiceCapacity chain(board,sites,true);
    for(int phase=0;phase<(start?1:2);phase++)for(int k=0;k<6;k++){
        int delay=delay6[k];bool feasible[8]={},any=false;
        for(int a=0;a<8;a++)if(board.known[p][a]>=0){
            feasible[a]=chain.after(p,a,fuel-delay,hp-delay/2,phase);any|=feasible[a];
        }
        if(!any)continue;vote[k*9]++;
        for(int a=0;a<8;a++)vote[k*9+1+a]+=feasible[a];
    }
    for(int phase=0;phase<(start?1:2);phase++){
        stats[15]++;
        array<int,8> times;for(int a=0;a<8;a++)times[a]=first_time(chain,p,a,fuel,hp,phase);
        int best=*min_element(times.begin(),times.end());if(best==inf)continue;
        stats[7]++;stats[8]+=best;stats[9]+=best*best;stats[11]+=count(times.begin(),times.end(),best)==1;
        for(int k=6;k<9;k++)vote[k*9]++;
        for(int a=0;a<8;a++){
            int regret=times[a]-best;vote[6*9+1+a]+=(regret==0);
            vote[7*9+1+a]+=exp(-min(100,regret)/2.0);
            vote[8*9+1+a]+=1.-min(16,regret)/16.0;
        }
    }
}
}
extern "C" __declspec(dllexport) int observed_fastest(const char* grid,int w,int h,const int* landmarks,int p,int f,int hp,int phase,int max_stock,int* times){
    Board b(grid,w,h);array<int,5> s;copy(landmarks,landmarks+5,s.begin());ServiceCapacity chain(b,s,true,max_stock);
    for(int a=0;a<8;a++)times[a]=first_time(chain,p,a,f,hp,phase);return 1;
}

extern "C" __declspec(dllexport) int load_tiles(const char* field,const char* surplus){
    ifstream f(field,ios::binary),d(surplus,ios::binary);char magic[8]={};f.read(magic,8);
    if(memcmp(magic,"TILEv001",8))return 0;
    partial_table.resize(4*6561*16);complete_table.resize(4*4096*16);densities.resize(4*101);
    f.read((char*)partial_table.data(),partial_table.size()*4);f.read((char*)complete_table.data(),complete_table.size()*4);
    d.read((char*)densities.data(),densities.size()*4);
    return bool(f)&&bool(d);
}

extern "C" __declspec(dllexport) int conditioned_worlds(const char* mem,int w,int h,int p,int prev,int goal,
        int fd,int rd,int pf,int pr,int fuel,int hp,int start,int attempts,int mode,unsigned seed,const double* posterior,
        double* vote,double* gradient,int* stats,char* saved,int* occupancy){
    if(mode<0||mode>2||partial_table.empty()||w%2==0||h%2==0)return 0;
    fill(vote,vote+81,0.0);fill(gradient,gradient+16,0.0);fill(stats,stats+16,0);stats[10]=100000;
    if(saved)fill(saved,saved+4*w*h,0);
    int n=w*h;if(occupancy)fill(occupancy,occupancy+14*n,0);
    auto add_pixels=[&](const vector<char>& board,int type){if(!occupancy)return;
        int* z=occupancy+type*7*n;
        for(int y=1;y<h-1;y++)for(int x=1;x<w-1;x++){int p=y*w+x;if(board[p]=='#')continue;
            z[p]++;bool e=board[p+1]!='#',s=board[p+w]!='#';z[n+p]+=e;z[2*n+p]+=s;z[3*n+p]+=e&&s&&board[p+w+1]!='#';
            z[4*n+p]+=e&&s;z[5*n+p]+=e&&board[p-1]!='#';z[6*n+p]+=s&&board[p-w]!='#';}};
    OriginEvidence origin(mem,w,h,p,goal,fuel,hp);auto sites=origin.site;
    vector<char> before(mem,mem+w*h);before[goal]='B';
    Board observed(before.data(),w,h);vector<int> firstmask;auto cur=observed.dist(p,&firstmask),old=observed.dist(prev);
    int now[]={fd,rd},previous[]={pf,pr};array<vector<Witness>,2> paths;array<vector<double>,2> cdf;
    for(int s=0;s<2;s++){
        auto lower=observed.dist(sites[2*s]),other=observed.dist(sites[2*s+1]);
        for(int v=0;v<w*h;v++)lower[v]=min(lower[v],other[v]);
        paths[s]=witnesses(observed,p,prev,s,sites.data(),now,previous,cur,old,firstmask,lower);
        double sum=0;for(auto& path:paths[s]){sum+=path.mass;cdf[s].push_back(sum);}
        stats[12+s]=int(paths[s].size());
    }
    unordered_set<uint64_t> seen;
    for(int t=0;t<attempts;t++){
        stats[0]++;mt19937 anchor(seed+uint32_t(t)*2654435761u),rng(seed+uint32_t(t)*2246822519u+374761393u);
        vector<char> fixed=before,grid;double g=uniform01(anchor);int spec=0;
        for(;spec<3;spec++){g-=posterior[spec];if(g<=0)break;}
        double density=densities[spec*101+(anchor()%101)];
        for(int s=0;s<2;s++)if(!paths[s].empty()){
            double z=uniform01(anchor)*cdf[s].back();auto ix=lower_bound(cdf[s].begin(),cdf[s].end(),z)-cdf[s].begin();
            reveal(fixed,w,paths[s][ix]);
        }
        bool ok=false;
        if(mode==2){ok=completion(fixed,w,h,goal,rng,(t%4)==1,grid);if(ok)decorate(grid,fixed,w,h,rng,t%4);}
        else ok=sample_learned(fixed,w,h,spec,mode,density,rng,grid);
        if(!ok)continue;
        uint64_t hash=1469598103934665603ULL;
        for(int i=0;i<w*h;i++){
            if(fixed[i]!='?'&&(fixed[i]=='#')!=(grid[i]=='#'))return -1;
            if(fixed[i]!='?')grid[i]=fixed[i];
            if(grid[i]=='?')return -2;
            hash^=uint64_t(grid[i]=='#');hash*=1099511628211ULL;
        }
        stats[1]++;if(!seen.insert(hash).second)continue;stats[2]++;
        add_pixels(grid,0);
        if(saved&&stats[2]<=2)copy(grid.begin(),grid.end(),saved+(stats[2]-1)*w*h);
        FieldReadings f(grid,w,h,sites);
        int err=abs(f.f[p]-fd)+abs(f.r[p]-rd)+(pf>=0?abs(f.f[prev]-pf):0)+(pr>=0?abs(f.r[prev]-pr):0);
        stats[10]=min(stats[10],err);
        if(f.f[p]==fd)stats[3]++;if(f.r[p]==rd)stats[4]++;if(f.f[p]==fd&&f.r[p]==rd)stats[5]++;
        if(err)continue;
        stats[6]++;add_pixels(grid,1);if(saved&&stats[6]<=2)copy(grid.begin(),grid.end(),saved+(stats[6]+1)*w*h);
        for(int a=0;a<8;a++){int q=f.b.known[p][a];if(q<0)continue;gradient[a]+=f.f[q]<fd;gradient[8+a]+=f.r[q]<rd;}
        chain_votes(f.b,sites,p,fuel,hp,start!=0,vote,stats);
    }
    return 1;
}
