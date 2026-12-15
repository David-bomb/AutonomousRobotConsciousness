// Approximate the generator-conditioned distribution of first decisions from public inputs.
#include "posterior.cpp"
namespace {
int outside(int n,int lo,int hi){return std::max(0,std::max(lo-n,n-hi));}
struct InitialWorld {
    std::array<int,5> sites;
    std::array<std::vector<int>,5> d;
    int kinds[2]{};
    int route(int p,int fuel,int hp,int phase,int depth)const{
        const int direct=d[4][p],budget=std::min(fuel,2*hp-phase);
        if(direct==0)return 0;
        if(std::min(fuel,hp)<=0)return 500;
        if(direct<=budget)return direct;
        if(!depth)return 500;
        int best=500;
        for(int i=0;i<4;i++){
            int n=d[i][p];
            if(!n||n>budget||n+d[4][sites[i]]>=best)continue;
            int f=i<2?100:fuel-n,h=i<2?hp-(phase+n)/2:100;
            if(f>0&&h>0)best=std::min(best,n+route(sites[i],f,h,(phase+n)%2,depth-1));
        }
        return best;
    }
};
void add_rooms(std::vector<char>& grid,const std::vector<char>& partial,int w,int h,std::mt19937& local){
    std::vector<int> centers;
    for(int y=3;y<h-3;y+=4)for(int x=3;x<w-3;x+=4)centers.push_back(y*w+x);
    std::shuffle(centers.begin(),centers.end(),local);
    int remaining=w*h/110;
    for(int c:centers){
        if(!remaining)break;
        int rx=1+local()%2;bool valid=true;
        for(int j=-1;j<=1;j++)for(int i=-rx;i<=rx;i++)if(partial[c+j*w+i]=='#')valid=false;
        if(valid){--remaining;for(int j=-1;j<=1;j++)for(int i=-rx;i<=rx;i++)grid[c+j*w+i]='.';}
    }
}
}
extern "C" __declspec(dllexport) int initial_worlds(const char* grid,int w,int h,int pos,const int* markers,
        const int* now,int fuel,int hp,int attempts,unsigned seed,double* result){
    using namespace std;
    // Three weightings, eight legal action scores and eight statistics per action.
    constexpr int groups=3,cols=8;
    fill(result,result+groups*8*cols,0.);
    Board known(grid,w,h);vector<int> rootmask;auto from=known.dist(pos,&rootmask);
    int unmeasured[2]={-1,-1};
    array<vector<Witness>,2> paths;array<vector<double>,2> sums;
    for(int k=0;k<2;k++){
        auto nearest=known.dist(markers[2*k]),other=known.dist(markers[2*k+1]);
        for(int u=0;u<w*h;u++)nearest[u]=min(nearest[u],other[u]);
        paths[k]=witnesses(known,pos,pos,k,markers,now,unmeasured,from,from,rootmask,nearest);
        double sum=0;for(auto& path:paths[k]){sum+=path.mass;sums[k].push_back(sum);}
    }
    constexpr int sizes[][2]={{9,13},{11,14},{13,17},{15,18}};
    constexpr int minDirect[]={28,38,48,58};
    constexpr int m1[][2]={{5,8},{3,6},{2,4},{0,2}},m2[][2]={{7,12},{5,9},{3,6},{1,4}};
    mt19937 local(seed);double peak[]={-1.e10,-1.e10,-1.e10},sum[3]{},sum2[3]{};
    int generated=0,first=fuel<hp?0:1,small=min(fuel,hp),big=max(fuel,hp);
    for(int t=0;t<attempts;t++){
        vector<char> forced(grid,grid+w*h),layout;
        for(int k=0;k<2;k++)if(!paths[k].empty()&&(t%5<3||t%5==3+k)){
            double r=generate_canonical<double,32>(local)*sums[k].back();
            auto j=lower_bound(sums[k].begin(),sums[k].end(),r)-sums[k].begin();
            reveal(forced,w,paths[k][j]);
        }
        int style=t%4;
        if(!completion(forced,w,h,markers[4],local,style,layout))continue;
        if(style==3)add_rooms(layout,forced,w,h,local);
        Board sample(layout.data(),w,h);
        InitialWorld world;
        for(int j=0;j<5;j++){world.sites[j]=markers[j];world.d[j]=sample.dist(markers[j]);}
        int direct=world.d[4][pos],besterr=100000,firstmask=0;
        for(int i=2*first;i<2*first+2;i++)for(int j=2*(1-first);j<2*(1-first)+2;j++){
            int f=world.d[i][pos],leg=world.d[j][markers[i]],last=world.d[4][markers[j]];
            int side=direct+2-f-world.d[4][markers[i]];
            int err=outside(f,4,min(27,direct/2))+outside(leg,4,43)+max(0,side)
                +max(0,big-min(99,direct-1))+max(0,last-93)+max(0,leg+last-99);
            for(int z=0;z<4;z++)if(z!=i&&z!=j)
                err+=max(0,4-world.d[z][pos])+max(0,direct+1-world.d[z][pos]-world.d[4][markers[z]]);
            int tiererr=10000;
            for(int level=0;level<4;level++)
                if(!outside(w/2,sizes[level][0],sizes[level][1])&&!outside(h/2,sizes[level][0],sizes[level][1]))
                    tiererr=min(tiererr,outside(direct,minDirect[level],minDirect[level]+26)+
                        outside(small-f,m1[level][0],m1[level][1])+outside(big-f-leg,m2[level][0],m2[level][1]));
            err+=tiererr;
            if(err<besterr){besterr=err;firstmask=0;}
            if(err==besterr)firstmask|=1<<i;
        }
        int gaugeerr=0;
        for(int k=0;k<2;k++)gaugeerr+=abs(min(world.d[2*k][pos],world.d[2*k+1][pos])-now[k]);
        double logmass[]={-.95*gaugeerr,-1.2*gaugeerr-.40*besterr,-2.2*gaugeerr-1.05*besterr};
        double mass[3];
        for(int g=0;g<groups;g++){
            if(logmass[g]>peak[g]){
                double ratio=exp(peak[g]-logmass[g]);
                for(int j=0;j<8*cols;j++)result[g*8*cols+j]*=ratio;
                sum[g]*=ratio;sum2[g]*=ratio*ratio;peak[g]=logmass[g];
            }
            mass[g]=exp(logmass[g]-peak[g]);sum[g]+=mass[g];sum2[g]+=mass[g]*mass[g];
        }
        ++generated;
        int cost[8],extra[8];fill(cost,cost+8,501);fill(extra,extra+8,501);
        for(int a=0;a<8;a++)if(known.known[pos][a]>=0){
            int v=known.known[pos][a],f=fuel-1,hpnow=hp;
            if(v==markers[0]||v==markers[1])f=100;
            if(v==markers[2]||v==markers[3])hpnow=100;
            cost[a]=world.route(v,f,hpnow,1,4);
            extra[a]=world.route(v,max(0,f-2),max(0,hpnow-1),1,4);
        }
        int optimal=*min_element(cost,cost+8);
        for(int a=0;a<8;a++){
            int v=known.known[pos][a];if(v<0)continue;
            double target=0;
            for(int i=0;i<4;i++)if((firstmask>>i)&1)target=max(target,double(world.d[i][v]<world.d[i][pos]));
            double value[]={double(cost[a]<500),double(cost[a]<500&&cost[a]==optimal),double(extra[a]<500),
                target,double(min(world.d[2*first][v],world.d[2*first+1][v])<min(world.d[2*first][pos],world.d[2*first+1][pos])),
                double(!gaugeerr&&!besterr),0.,0.};
            for(int g=0;g<groups;g++)for(int j=0;j<6;j++)result[(g*8+a)*cols+j]+=mass[g]*value[j];
        }
    }
    for(int g=0;g<groups;g++)for(int a=0;a<8;a++){
        double* out=result+(g*8+a)*cols;
        for(int j=0;j<6;j++)out[j]/=max(1.e-50,sum[g]);
        out[6]=sum[g]*sum[g]/max(1.e-50,sum2[g]);out[7]=peak[g];
    }
    return generated;
}
