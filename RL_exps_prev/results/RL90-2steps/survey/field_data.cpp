// Dense shortest-route targets for training only. Inference receives ordinary observations.
#include "opening_data.cpp"

namespace {
constexpr int field_record = dims + side*side + 24;

void route_field(const char* grid, Opening& world, const Mission& mission, int pos,
                 int fuel, int health, int parity, const int* perm, uint8_t* labels) {
    const auto& travelled = world.dist(pos);
    const int w=world.w, h=world.h;
    // goal_input's permutation provides the canonical images of east and south.
    const int east=perm[1], south=perm[2];
    int measured[] = {mission.nearest(pos,0),mission.nearest(pos,1),(*mission.d[4])[pos]};
    for (int j=-radius;j<=radius;j++) for (int i=-radius;i<=radius;i++) {
        int x=pos%w+i, y=pos/w+j;
        int u=i*dx[east]+j*dx[south]+radius, v=i*dy[east]+j*dy[south]+radius;
        uint8_t value=0;
        if(x>=0 && y>=0 && x<w && y<h && grid[y*w+x]!='#') {
            int p=y*w+x;
            value=1;
            int remaining[]={mission.nearest(p,0),mission.nearest(p,1),(*mission.d[4])[p]};
            for(int k=0;k<3;k++) {
                int excess=travelled[p]+remaining[k]-measured[k];
                if(excess==0)value|=1<<(1+k);
                if(k<2 && excess<=2)value|=1<<(4+k);
            }
        }
        labels[v*side+u]=value;
    }
    auto edge=labels+side*side;
    for(int a=0;a<8;a++) {
        auto entry=edge+3*perm[a];
        int p=world.edges[pos][a];
        if(p<0){entry[0]=entry[1]=entry[2]=255;continue;}
        bool at_fuel=p==mission.sites[0] || p==mission.sites[1];
        bool at_repair=p==mission.sites[2] || p==mission.sites[3];
        for(int k=0;k<3;k++) {
            int reserve=2*k;
            int f=at_fuel?100:fuel-1-reserve, hp=at_repair?100:health-parity-k;
            entry[k]=uint8_t(mission.remaining(p,f,hp,parity^1,3));
        }
    }
}
}

extern "C" __declspec(dllexport) int field_samples(const char* grid,int w,int h,int tier,
    unsigned seed,int placements,int cap,uint8_t* out) {
    Opening world(grid,w,h);
    mt19937 rng(seed);
    int rows=0;
    for(int trial=0;trial<placements && rows<cap;trial++) {
        Placement placement;
        if(!placement.sample(world,tier,rng))continue;
        Mission mission(world,placement);
        int pos=placement.start, fuel=placement.f, health=placement.h, last=-1, previous[]={-1,-1};
        string memory(w*h,'?');
        for(int i=0;i<4;i++)memory[placement.sites[i]]=i<2?'F':'R';
        int target=trial%3, maximum=min(rows+7,cap);
        for(int t=0;t<52 && rows<maximum && min(fuel,health)>0 && pos!=placement.sites[4];t++) {
            for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++) {
                int p=pos+i+j*w;
                memory[p]=grid[p]=='#'?'#':'.';
                for(int k=0;k<5;k++)if(p==placement.sites[k])memory[p]=k==4?'B':k<2?'F':'R';
            }
            int now[]={mission.nearest(pos,0),mission.nearest(pos,1)};
            int degree=count_if(world.edges[pos].begin(),world.edges[pos].end(),[](int q){return q>=0;});
            if(degree>=2 && (t==0 || rng()%100 < (degree>2?80:14))) {
                auto row=out+field_record*rows++;
                int perm[8];
                goal_input(memory.c_str(),w,h,pos,placement.sites.data(),now,previous,last<0?0:dx[last],
                           last<0?0:dy[last],fuel,health,row,perm);
                route_field(grid,world,mission,pos,fuel,health,t%2,perm,row+dims);
            }
            if(now[0]==0)target=1;
            if(now[1]==0)target=0;
            int choice=-1;
            double best=-1.e20;
            bool explore=rng()%100<12;
            for(int a=0;a<8;a++) {
                int p=world.edges[pos][a];
                if(p<0)continue;
                int d=target<2?mission.nearest(p,target):(*mission.d[4])[p];
                double score=(rng()%1000)/1000. - (explore?0.:2.*d);
                if(last>=0 && dx[a]==-dx[last] && dy[a]==-dy[last])score-=.4;
                if(score>best){best=score;choice=a;}
            }
            previous[0]=now[0];previous[1]=now[1];pos=world.edges[pos][choice];last=choice;
            fuel--;health-=t%2;
            if(pos==placement.sites[0] || pos==placement.sites[1])fuel=100;
            if(pos==placement.sites[2] || pos==placement.sites[3])health=100;
        }
    }
    return rows;
}
