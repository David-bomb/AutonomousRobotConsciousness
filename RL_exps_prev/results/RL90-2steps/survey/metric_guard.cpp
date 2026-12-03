// Existential upper bound on possible successful routes. Unknown cells may all be open.
// Each assignment identifies a nearest F/R site for the current and previous measurements.
#include <algorithm>
#include <array>
#include <vector>
namespace {
using namespace std;
constexpr int dx[]={0,1,0,-1,1,1,-1,-1},dy[]={-1,0,1,0,-1,1,1,-1};
constexpr int inf=10000,N=8;
using M=array<array<int,N>,N>;
using Graph=vector<array<int,8>>;
Graph roads(const char* m,int w,int h,bool unknown){
    auto ok=[&](int x,int y){return x>=0&&y>=0&&x<w&&y<h&&m[y*w+x]!='#'&&(unknown||m[y*w+x]!='?');};
    Graph g(w*h);
    for(int y=0;y<h;++y)for(int x=0;x<w;++x){
        auto& row=g[y*w+x];row.fill(-1);
        if(!ok(x,y))continue;
        for(int k=0;k<8;++k){int a=x+dx[k],b=y+dy[k];
            if(ok(a,b)&&ok(a,y)&&ok(x,b))row[k]=b*w+a;
        }
    }
    return g;
}
vector<int> dist(const Graph& g,int p){
    vector<int>d(g.size(),inf),q{p};d[p]=0;
    for(size_t i=0;i<q.size();++i)for(int v:g[q[i]])if(v>=0&&d[v]==inf){d[v]=d[q[i]]+1;q.push_back(v);}
    return d;
}
void equality(M& low,M& high,int i,int j,int value){
    low[i][j]=low[j][i]=max(low[i][j],value);
    high[i][j]=high[j][i]=min(high[i][j],value);
}
bool close_bounds(M& low,M& high){
    for(int k=0;k<N;++k)for(int i=0;i<N;++i)for(int j=i+1;j<N;++j)
        high[i][j]=high[j][i]=min(high[i][j],high[i][k]+high[k][j]);
    // Upper bounds are closed; propagate each lower bound across any two known upper paths.
    M left=low;
    for(int i=0;i<N;++i)for(int k=0;k<N;++k)for(int j=0;j<N;++j)
        left[i][j]=max(left[i][j],low[k][j]-high[i][k]);
    for(int i=0;i<N;++i)for(int j=0;j<N;++j){
        for(int k=0;k<N;++k)low[i][j]=max(low[i][j],left[i][k]-high[k][j]);
        if(low[i][j]>high[i][j])return false;
    }
    return true;
}
bool feasible(const M& low,int fuel,int hp,int extra){
    if(low[2][7]==0)return true;
    if(min(fuel,hp)<=0)return false;
    struct S{int p,f,h;};
    vector<S> queue{{2,fuel,hp}};
    for(size_t k=0;k<queue.size();++k){
        auto s=queue[k];
        if(low[s.p][7]+extra<=min(s.f,s.h))return true;
        for(int j=3;j<7;++j){
            if(s.p==j)continue;
            int d=low[s.p][j]+extra;
            if(d>min(s.f,s.h))continue;
            int f=j<=4?100:s.f-d,h=j<=4?s.h-d:200;
            if(min(f,h)<=0)continue;
            bool inferior=false;
            for(auto old:queue)if(old.p==j&&old.f>=f&&old.h>=h){inferior=true;break;}
            if(!inferior)queue.push_back({j,f,h});
        }
    }
    return false;
}
}
extern "C" __declspec(dllexport) void metric_options(const char* m,int w,int h,int pos,int previous,
    const int* sites,const int* now,const int* old,int fuel,int hp,int* out){
    using namespace std;
    fill(out,out+8*4,0);
    auto known=roads(m,w,h,false),optimistic=roads(m,w,h,true);
    array<int,N> points{pos,previous,pos,sites[0],sites[1],sites[2],sites[3],sites[4]};
    array<vector<int>,N> kd,od;
    for(int i=0;i<N;++i)if(i!=2){kd[i]=dist(known,points[i]);od[i]=dist(optimistic,points[i]);}
    for(int a=0;a<8;++a){
        int q=known[pos][a];if(q<0)continue;
        points[2]=q;M low{},high{};
        for(int i=0;i<N;++i)for(int j=i+1;j<N;++j){
            const int k=i==2?j:i,p=i==2?points[i]:points[j];
            low[i][j]=low[j][i]=od[k][p];high[i][j]=high[j][i]=kd[k][p];
        }
        for(int s=0;s<2;++s)for(int j=3+2*s;j<5+2*s;++j){
            low[0][j]=low[j][0]=max(low[0][j],now[s]);
            if(old[s]>=0)low[1][j]=low[j][1]=max(low[1][j],old[s]);
        }
        int ff=(q==sites[0]||q==sites[1])?100:fuel-1;
        // Most favorable compatible global phase, so an impossibility is valid for both phases.
        int hh=(q==sites[2]||q==sites[3])?200:2*hp-1;
        for(int assignment=0;assignment<(old[0]<0?4:16);++assignment){
            M l=low,u=high;
            for(int s=0;s<2;++s){
                equality(l,u,0,3+2*s+((assignment>>s)&1),now[s]);
                if(old[s]>=0)equality(l,u,1,3+2*s+((assignment>>(2+s))&1),old[s]);
            }
            if(!close_bounds(l,u))continue;
            out[4*a]++;
            for(int i=0;i<3;++i)out[4*a+1+i]+=feasible(l,ff,hh,i==0?0:i==1?3:8);
        }
    }
}
