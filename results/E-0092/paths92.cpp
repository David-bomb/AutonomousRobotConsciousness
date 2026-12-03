#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

// Maze action order N, E, S, W, NE, SE, SW, NW.
constexpr int dx[8]={0,1,0,-1,1,1,-1,-1};
constexpr int dy[8]={-1,0,1,0,-1,1,1,-1};
constexpr double rho=.82;
using Neighbors=std::array<int,8>;
using Rates=std::array<double,8>;

extern "C" __declspec(dllexport) int solve92(const uint8_t* grid,int h,int w,int s,int goal,int target,
                                             int budget,int oriented,double* low,double* rem,double* backup,int* distance){
    if(h<1||w<1||budget<0||budget>32||s<0||goal<0||target<0||s>=h*w||goal>=h*w||target>=h*w)return -1;
    const int n=h*w;
    std::fill(low,low+24,0.);
    std::fill(rem,rem+24,0.);
    std::fill(backup,backup+8,0.);
    *distance=-1;
    std::vector<Neighbors> adj(n);
    std::vector<std::array<uint8_t,8>> unknown(n);
    for(int v=0;v<n;++v){
        adj[v].fill(-1);
        if(grid[v]=='#')continue;
        int x=v%w,y=v/w;
        for(int a=0;a<8;++a){
            int xx=x+dx[a],yy=y+dy[a];
            if(xx<0||xx>=w||yy<0||yy>=h)continue;
            int dest=yy*w+xx, side1=y*w+xx,side2=yy*w+x;
            if(grid[dest]=='#'||grid[side1]=='#'||grid[side2]=='#')continue;
            adj[v][a]=dest;
            unknown[v][a]=grid[v]=='?'||grid[dest]=='?'||grid[side1]=='?'||grid[side2]=='?';
        }
    }
    int degree=0;
    for(int a=0;a<8;++a)if(adj[s][a]>=0)++degree;
    if(degree==0){backup[0]=1.;return 5;}
    for(int a=0;a<8;++a)if(adj[s][a]>=0)backup[a]=1./degree;
    if(s==target)return 3;
    if(s==goal || grid[target]=='#')return 2;
    std::vector<int> d(n,-1),order{target};
    d[target]=0;
    for(size_t i=0;i<order.size();++i){
        int v=order[i];
        for(int u:adj[v])if(u>=0 && d[u]<0 && (u!=goal||goal==target)){
            d[u]=d[v]+1;
            order.push_back(u);
        }
    }
    if(d[s]<0)return 2;
    *distance=d[s];
    int shortest=0;
    for(int u:adj[s])if(u>=0 && d[u]==d[s]-1)++shortest;
    for(int a=0;a<8;++a)
        backup[a]=(adj[s][a]>=0 && d[adj[s][a]]==d[s]-1)?1./shortest:0.;
    if(n>4096 || d[s]>256)return 4;
    const double bias[3]={1.5,2.5,1.9},penalty[3]={0,.8,1.6},turn[3]={0,1.5,-.65};
    for(int j=0;j<3;++j){
        const int nh=oriented && j>0?8:1;
        double factors[9][8];
        for(int k=0;k<9;++k)for(int a=0;a<8;++a){
            double cosine=k==8?0.:(dx[k]*dx[a]+dy[k]*dy[a])/
                std::sqrt(double((dx[k]*dx[k]+dy[k]*dy[k])*(dx[a]*dx[a]+dy[a]*dy[a])));
            factors[k][a]=std::exp(oriented?turn[j]*cosine:0.);
        }
        double basic[4][2];
        for(int e=0;e<4;++e)for(int z=0;z<2;++z)basic[e][z]=std::exp(-bias[j]*e-penalty[j]*z);
        const int states=n*nh;
        std::vector<Rates> weights(states);
        std::vector<std::array<int8_t,8>> excess(n);
        Rates first{};
        for(int v:order){
            if(d[v]>d[s]+budget+1)break;
            if(v==target)continue;
            for(int a=0;a<8;++a){
                int u=adj[v][a];
                excess[v][a]=(u<0||d[u]<0)?3:1+d[u]-d[v];
            }
            auto prepare=[&](int heading,Rates& row){
                double sum=0.;
                for(int a=0;a<8;++a){
                    int u=adj[v][a],e=excess[v][a];
                    row[a]=u<0?0.:basic[e][unknown[v][a]]*factors[heading][a];
                    sum+=row[a];
                }
                for(int a=0;a<8;++a){
                    int e=excess[v][a];
                    row[a]*=(e==0?1.:e==1?rho:rho*rho)/sum;
                }
            };
            for(int k=0;k<nh;++k)prepare(nh==1?8:k,weights[v*nh+k]);
            if(v==s)prepare(8,first);
        }
        // Every stored pair is (known success mass, upper bound on omitted mass).
        using Bound=std::array<double,2>;
        std::vector<Bound> layers(3*states);
        auto state=[&](int k,int v,int a)->Bound&{return layers[(k%3)*states+v*nh+(nh==1?0:a)];};
        for(int k=0;k<=budget;++k){
            for(int a=0;a<nh;++a)state(k,target,a)={1.,0.};
            for(int v:order){
                if(v==target)continue;
                // States outside this cone cannot influence the root for total budget.
                if(d[v]>d[s]+budget-k+1)break;
                for(int heading=0;heading<nh;++heading){
                    double l=0.,r=0.;
                    const Rates& row=weights[v*nh+heading];
                    for(int a=0;a<8;++a){
                        int u=adj[v][a];
                        if(u<0||d[u]<0)continue;
                        int e=excess[v][a];
                        if(e>k){r+=row[a];continue;}
                        auto sub=state(k-e,u,a);
                        l+=row[a]*sub[0];
                        r+=row[a]*sub[1];
                    }
                    state(k,v,heading)={l,r};
                }
            }
        }
        for(int a=0;a<8;++a){
            int u=adj[s][a];
            if(u<0||d[u]<0)continue;
            int e=excess[s][a];
            if(e>budget){rem[8*j+a]=first[a];continue;}
            const auto sub=state(budget-e,u,a);
            low[8*j+a]=first[a]*sub[0];
            rem[8*j+a]=first[a]*sub[1];
        }
    }
    return 0;
}
