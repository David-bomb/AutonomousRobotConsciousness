// New physically feasible landmark placements on real TRAIN layouts. Focus on the first forks.
#include "goal_data.cpp"
namespace {
struct Opening {
    int w,h;vector<int> cells;vector<array<int,8>> edges;vector<vector<short>> distances;
    Opening(const char* grid,int W,int H):w(W),h(H),edges(W*H),distances(W*H){
        for(int p=0;p<w*h;p++){
            edges[p].fill(-1);if(grid[p]=='#')continue;cells.push_back(p);
            for(int a=0;a<8;a++){int v=p+dx[a]+w*dy[a];if(grid[v]!='#'&&grid[p+dx[a]]!='#'&&grid[p+w*dy[a]]!='#')edges[p][a]=v;}
        }
    }
    const vector<short>& dist(int origin){
        if(!distances[origin].empty())return distances[origin];
        auto& d=distances[origin];d.assign(w*h,20000);vector<int> q{origin};d[origin]=0;
        for(size_t i=0;i<q.size();i++)for(int v:edges[q[i]])if(v>=0&&d[v]==20000){d[v]=d[q[i]]+1;q.push_back(v);}
        return d;
    }
};
struct Placement {
    array<int,5> sites;int start,f,h;
    bool sample(Opening& world,int level,mt19937& rng){
        constexpr int base[]={28,38,48,58},min1[]={5,3,2,0},width1[]={4,4,3,3},min2[]={7,5,3,1},width2[]={6,5,4,4};
        auto& cells=world.cells;start=cells[rng()%cells.size()];auto& da=world.dist(start);
        vector<int> goals,firsts,seconds,decoys;
        for(int p:cells)if(da[p]>=base[level]&&da[p]<=base[level]+26)goals.push_back(p);
        if(goals.empty())return false;
        int b=goals[rng()%goals.size()],direct=da[b];auto& db=world.dist(b);
        for(int p:cells)if(da[p]>=4&&da[p]<=min(27,direct/2)&&da[p]+db[p]>=direct+2)firsts.push_back(p);
        shuffle(firsts.begin(),firsts.end(),rng);
        for(int j=0;j<min(16,int(firsts.size()));j++){
            int first=firsts[j],m1=min1[level]+rng()%width1[level],m2=min2[level]+rng()%width2[level];
            auto& df=world.dist(first);seconds.clear();
            for(int p:cells)if(p!=start&&p!=b&&p!=first&&df[p]>=4&&df[p]<=43&&da[first]+df[p]+m2<min(direct,100)&&db[p]+df[p]<=99&&db[p]<=93)
                seconds.push_back(p);
            if(seconds.empty())continue;
            int second=seconds[rng()%seconds.size()],small=da[first]+m1,large=da[first]+df[second]+m2;
            if(small>=direct||large>=direct)continue;
            decoys.clear();for(int p:cells)if(p!=first&&p!=second&&p!=b&&da[p]>=4&&da[p]+db[p]>direct)decoys.push_back(p);
            if(decoys.size()<2)continue;
            int i=rng()%decoys.size(),extra=decoys[i];swap(decoys[i],decoys.back());decoys.pop_back();
            bool fuel_first=rng()%2;sites={fuel_first?first:second,extra,fuel_first?second:first,decoys[rng()%decoys.size()],b};
            if(sites[0]>sites[1])swap(sites[0],sites[1]);if(sites[2]>sites[3])swap(sites[2],sites[3]);
            f=fuel_first?small:large;h=fuel_first?large:small;return true;
        }return false;
    }
};
struct Mission {
    array<const vector<short>*,5> d;array<int,5> sites;
    Mission(Opening& w,const Placement& pl):sites(pl.sites){for(int k=0;k<5;k++)d[k]=&w.dist(sites[k]);}
    int nearest(int p,int k)const{return min((*d[2*k])[p],(*d[2*k+1])[p]);}
    int remaining(int p,int f,int h,int phase,int depth)const{
        int b=(*d[4])[p],budget=min(f,2*h-phase);
        if(!b)return 0;if(min(f,h)<=0)return 200;
        if(b<=budget)return b;if(depth==0)return 200;
        int best=200;
        for(int k=0;k<4;k++){
            int n=(*d[k])[p];if(!n||n>budget||n+(*d[4])[sites[k]]>=best)continue;
            int nf=k<2?100:f-n,nh=k<2?h-(phase+n)/2:100;
            best=min(best,n+remaining(sites[k],nf,nh,(phase+n)%2,depth-1));
        }return best;
    }
};
}
extern "C" __declspec(dllexport) int opening_samples(const char* grid,int w,int h,int tier,unsigned seed,int placements,int cap,uint8_t* out,int* accepted){
    Opening world(grid,w,h);mt19937 rng(seed);int rows=0;*accepted=0;
    for(int attempt=0;attempt<placements*4 && *accepted<placements && rows<cap;attempt++){
        Placement pl;if(!pl.sample(world,tier,rng))continue;++*accepted;
        Mission m(world,pl);int p=pl.start,f=pl.f,hp=pl.h,last=-1,old[]={-1,-1};
        string memory(w*h,'?');for(int k=0;k<4;k++)memory[pl.sites[k]]=k<2?'F':'R';
        const int end=min(rows+5,cap);int length=5+rng()%19;
        for(int t=0;t<length&&rows<end&&min(f,hp)>0;t++){
            for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++){int a=p+i+j*w;char c=grid[a]=='#'?'#':'.';
                for(int k=0;k<5;k++)if(a==pl.sites[k])c=k==4?'B':k<2?'F':'R';memory[a]=c;}
            int now[]={m.nearest(p,0),m.nearest(p,1)};
            if(!now[0]||!now[1]||p==pl.sites[4])break;
            array<int,8> next,df,dr;int best=200,degree=0;
            for(int a=0;a<8;a++){
                int v=world.edges[p][a];next[a]=200;df[a]=dr[a]=3;
                if(v<0)continue;++degree;
                df[a]=m.nearest(v,0)-now[0]+1;dr[a]=m.nearest(v,1)-now[1]+1;
                bool F=v==pl.sites[0]||v==pl.sites[1],R=v==pl.sites[2]||v==pl.sites[3];
                next[a]=m.remaining(v,F?100:f-1,R?100:hp-t%2,(t+1)%2,3);best=min(best,next[a]);
            }
            if(degree>=2 && (t==0||degree>=3||rng()%4==0)){
                auto row=out+rows*(dims+32);int perm[8];
                goal_input(memory.c_str(),w,h,p,pl.sites.data(),now,old,last<0?0:dx[last],last<0?0:dy[last],f,hp,row,perm);
                for(int a=0;a<8;a++){
                    uint8_t* label=row+dims+4*perm[a];int v=world.edges[p][a];
                    label[0]=df[a];label[1]=dr[a];label[2]=v<0?255:next[a]>=200?200:min(199,next[a]-best);
                    label[3]=v<0?255:(*m.d[4])[v]-(*m.d[4])[p]+1;
                }rows++;
            }
            int target=0;double top=-1.e20;
            for(int a=0;a<8;a++)if(world.edges[p][a]>=0){
                double value=(rng()%1000)/1000.;
                if(attempt%4==0)value-=4.*df[a]+.03*next[a];
                else if(attempt%4==1)value-=4.*dr[a]+.03*next[a];
                else value-=.80*min(20,next[a]-best);
                if(last>=0&&dx[a]==-dx[last]&&dy[a]==-dy[last])value-=.21;
                if(value>top){top=value;target=a;}
            }
            if(rng()%6==0){int a=rng()%8;if(world.edges[p][a]>=0)target=a;}
            old[0]=now[0];old[1]=now[1];p=world.edges[p][target];last=target;f--;if(t%2)hp--;
        }
    }return rows;
}
