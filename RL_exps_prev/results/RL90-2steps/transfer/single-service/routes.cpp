// Action-conditioned routes to possible observation frontiers and known service returns.
#include <array>
#include <algorithm>
#include <queue>
#include <cmath>
#include <vector>
using namespace std;
namespace {
constexpr int inf=10000,D=27;
const int dx[]={0,1,0,-1,1,1,-1,-1},dy[]={-1,0,1,0,-1,1,1,-1};
using Edges=vector<array<int,8>>;
vector<int> paths(const Edges& g,const Edges& weight,int start,int forbidden=-1){
    vector<int> dist(g.size(),inf);
    if(start<0)return dist;
    using P=pair<int,int>;
    priority_queue<P,vector<P>,greater<P>> queue;
    queue.push({0,start});dist[start]=0;
    while(!queue.empty()){
        auto [t,p]=queue.top();queue.pop();
        if(t!=dist[p])continue;
        for(int a=0;a<8;a++){
            int v=g[p][a];if(v<0||v==forbidden)continue;
            int n=t+weight[p][a];if(dist[v]<=n)continue;dist[v]=n;queue.push({n,v});
        }
    }
    return dist;
}
}
extern "C" __declspec(dllexport) void route_fields(const char* map,int w,int h,int pos,const int* sites,
        int kind,int fuel,int health,int other_dist,double* out){
    int n=w*h;
    Edges known(n),open(n),sparse(n),unit(n),weighted(n);
    vector<int> frontier(n);
    auto pass=[&](int p){return map[p]!='#';};
    auto lattice=[&](int p){return pass(p) && (map[p]!='?' || ((p%w)%2 || (p/w)%2));};
    for(int p=0;p<n;p++){
        known[p].fill(-1);open[p].fill(-1);sparse[p].fill(-1);unit[p].fill(1);weighted[p].fill(1);
        if(!pass(p))continue;
        int x=p%w,y=p/w;
        for(int a=0;a<8;a++){
            int X=x+dx[a],Y=y+dy[a];
            if(X<0||Y<0||X>=w||Y>=h)continue;
            int q=Y*w+X,i=y*w+X,j=Y*w+x;
            if(!pass(q)||!pass(i)||!pass(j))continue;
            open[p][a]=q;
            if(lattice(p)&&lattice(q)&&lattice(i)&&lattice(j))sparse[p][a]=q;
            bool hidden=(map[p]=='?'||map[q]=='?'||map[i]=='?'||map[j]=='?');
            if(!hidden)known[p][a]=q;
            else {weighted[p][a]=3;frontier[p]++;}
        }
    }
    int target=kind==0?3:1,back=kind==0?1:3;
    array<vector<int>,5> sk,sw,kn;
    for(int j=0;j<5;j++){
        sk[j]=paths(sparse,unit,sites[j]);sw[j]=paths(sparse,weighted,sites[j]);kn[j]=paths(known,unit,sites[j]);
    }
    const int margin=kind==0?2*health-1:fuel;
    for(int a=0;a<8;a++){
        double* f=out+a*D;
        fill(f,f+D,0.);
        int q=known[pos][a];if(q<0)continue;
        auto prefix=paths(known,unit,q,pos);f[0]=1;
        int knownBack=min(kn[back][q],kn[back+1][q]);
        int knownOther=min(kn[target][q],kn[target+1][q]);
        f[1]=-min(120,1+kn[0][q]);
        f[2]=-min(120,1+knownBack);
        f[3]=-min(120,1+knownOther);
        f[4]=-min(120,sk[0][q]);f[5]=-min(160,sw[0][q]);
        f[6]=-min(120,min(sk[target][q],sk[target+1][q]));
        f[7]=-min(160,min(sw[target][q],sw[target+1][q]));
        fill(f+8,f+23,-1000.);
        double evidence=0,shortest=inf;
        for(int u=0;u<n;u++)if(prefix[u]<min(fuel,2*health) && frontier[u]){
            int leg=prefix[u]+1;
            if(leg>min(fuel,2*health))continue;
            int home=min(kn[back][u],kn[back+1][u]);
            double goal=sk[0][u],service=min(sk[target][u],sk[target+1][u]);
            double wg=sw[0][u],ws=min(sw[target][u],sw[target+1][u]);
            double uncertainty=frontier[u]*.13;
            f[8]=max(f[8],-leg-goal+uncertainty);
            f[9]=max(f[9],-leg-1.7*goal+uncertainty);
            f[10]=max(f[10],-leg-.72*wg+uncertainty);
            f[11]=max(f[11],-leg-.95*wg+uncertainty);
            double excess=max(0.,leg+1.3*goal-min(fuel,2*health-1));
            f[12]=max(f[12],-leg-1.4*goal-2*excess+uncertainty);
            double risk=max(0.,leg+home+3.-(kind==0?fuel:2*health-1));
            f[13]=max(f[13],-leg-1.1*goal-4*risk+uncertainty);
            f[14]=max(f[14],-leg-1.1*goal-2*max(0.,leg+home+10.-min(fuel,2*health-1))+uncertainty);
            f[15]=max(f[15],-leg-1.1*service+uncertainty);
            f[16]=max(f[16],-leg-.78*ws+uncertainty);
            f[17]=max(f[17],-leg-1.3*service-.3*goal+uncertainty);
            double remaining=other_dist-leg;
            if(remaining>=-1 && service<=remaining+2){
                double fit=abs(remaining-(.45*service+.55*ws));
                f[18]=max(f[18],-fit-.13*leg-.04*goal+uncertainty);
                evidence+=exp(-.28*fit-.07*leg)*frontier[u];
            }
            for(int j=target;j<target+2;j++){
                double leg2=sk[j][u],after=sk[0][sites[j]];
                double waste=max(0.,leg+1.4*leg2-margin);
                f[19]=max(f[19],-leg-1.4*leg2-.3*after-2.*waste+uncertainty);
            }
            f[20]=max(f[20],-leg-.65*min(goal,service)+uncertainty);
            f[21]=max(f[21],-leg-.45*goal-.5*service+uncertainty);
            f[22]=max(f[22],-leg-.97*goal-.2*home+uncertainty);
            shortest=min(shortest,double(leg));
        }
        f[23]=log1p(evidence);f[24]=-min(100.,shortest);
        f[25]=frontier[q];f[26]=min(120,knownBack);
    }
}
