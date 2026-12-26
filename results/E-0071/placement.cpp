// Conditional pre-rejection law for B and all labelled stations on one proposed road graph.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <vector>
using namespace std;
namespace {
constexpr int DX[8]={1,0,-1,0,1,1,-1,-1},DY[8]={0,1,0,-1,1,-1,-1,1};
constexpr int ACT[8]={1,2,3,0,5,4,7,6},INF=100000000;
struct Geometry {
 int w,h,n,count=0;
 vector<array<int,8>> edge;vector<int> deg;
 Geometry(const uint8_t* g,int W,int H):w(W),h(H),n(W*H),edge(n),deg(n){
  for(int p=0;p<n;p++){
   count+=bool(g[p]);
   for(int a=0;a<8;a++){
    int x=p%w,y=p/w,nx=x+DX[a],ny=y+DY[a];edge[p][a]=-1;
    if(nx>=0&&nx<w&&ny>=0&&ny<h&&g[p]&&g[ny*w+nx]&&g[y*w+nx]&&g[ny*w+x]){edge[p][a]=ny*w+nx;deg[p]++;}
   }
  }
 }
 vector<int> wave(int start,vector<int>* parent=nullptr,vector<int>* masks=nullptr)const {
  vector<int>d(n,-1),q(n);int lo=0,hi=0;d[start]=0;q[hi++]=start;
  if(parent)parent->assign(n,-1);
  if(masks)masks->assign(n,0);
  while(lo<hi){int p=q[lo++];for(int a=0;a<8;a++){
   int t=edge[p][a];if(t<0)continue;
   if(d[t]<0){d[t]=d[p]+1;q[hi++]=t;if(parent)(*parent)[t]=p;}
   if(masks&&d[t]==d[p]+1)(*masks)[t]|=p==start?(1<<ACT[a]):(*masks)[p];
  }}
  return d;
 }
 vector<double> jitter(int src)const{
  vector<double> mass(n),next(n),out(n);mass[src]=1;out[src]=.34;
  vector<int> active={src},touched;
  for(int step=1;step<=5;step++){
   touched.clear();
   for(int p:active){
    if(!deg[p]){if(next[p]==0)touched.push_back(p);next[p]+=mass[p];continue;}
    double piece=mass[p]/deg[p];for(int t:edge[p])if(t>=0){if(next[t]==0)touched.push_back(t);next[t]+=piece;}
   }
   for(int p:active)mass[p]=0;
   for(int t:touched){mass[t]=next[t];out[t]+=(.66/5)*next[t];next[t]=0;}
   active=touched;
  }
  return out;
 }
};
double logchoose(int n,int k){
 if(k<0||k>n)return -INFINITY;
 return lgamma(n+1.)-lgamma(k+1.)-lgamma(n-k+1.);
}
double extras(int n,int f,int r,int pf,int pr){
 int pool=n-2-pf-pr,ef=f-pf,er=r-pr;
 return -logchoose(pool,ef)-logchoose(pool-ef,er);
}
double far_prob(int n,int rank){
 double out=0;
 for(int k=int(.62*n);k<=rank;k++){
  double width=min(.95,(k+1.)/n)-max(.62,double(k)/n);
  if(width>0)out+=width/(.33*(n-k));
 }
 return out;
}
vector<double> origins(const vector<int>& path,int n,double lo,double hi){
 vector<double> out(n);int d=(int)path.size()-1;
 for(int j=0;j<=d;j++){
  double mass=max(0.,min(hi,(j+.5)/d)-max(lo,(j-.5)/d))/(hi-lo);
  out[path[max(1,min(d-1,j))]]+=mass;
 }
 return out;
}
}
extern "C" __declspec(dllexport) int fix71(uint8_t* g,const uint8_t* hard,int w,int h,int pos){
 const int n=w*h;vector<int>cost(n,INF),prev(n,-1);deque<int>q={pos};cost[pos]=0;
 while(!q.empty()){
  int p=q.front();q.pop_front();
  for(int a=0;a<4;a++){
   int nx=p%w+DX[a],ny=p/w+DY[a];if(nx<0||nx>=w||ny<0||ny>=h)continue;
   int t=ny*w+nx;if(hard[t]==2)continue;
   int delta=!g[t],v=cost[p]+delta;
   if(v<cost[t]){cost[t]=v;prev[t]=p;if(delta)q.push_back(t);else q.push_front(t);}
  }
 }
 vector<uint8_t>joined(n);joined[pos]=1;
 for(int t=0;t<n;t++)if(hard[t]==1){
  if(cost[t]==INF)return 0;
  for(int p=t;p>=0&&!joined[p];p=prev[p]){g[p]=joined[p]=1;}
 }
 Geometry world(g,w,h);auto dist=world.wave(pos);
 for(int p=0;p<n;p++)if(dist[p]<0)g[p]=0;
 return 1;
}
extern "C" __declspec(dllexport) int law71(const uint8_t* road,int w,int h,int pos,const int* sites,const int* types,int m,
  const int* starts,int ns,double* prob,double* facts,int* masks,int* readings){
 Geometry g(road,w,h);
 int f=0,r=0;for(int j=1;j<m;j++){f+=types[j]==1;r+=types[j]==2;}
 vector<int>bits;auto root=g.wave(pos,nullptr,&bits);
 if(count_if(root.begin(),root.end(),[](int d){return d>=0;})!=g.count||g.count<m+1)return 0;
 readings[0]=readings[1]=INF;
 for(int j=0;j<m;j++){if(root[sites[j]]<0)return 0;masks[j]=bits[sites[j]];if(j)readings[types[j]-1]=min(readings[types[j]-1],root[sites[j]]);}
 for(int j=0;j<2;j++)if(readings[j]==INF)readings[j]=-1;
 vector<vector<double>>walk;for(int j=0;j<m;j++)walk.push_back(g.jitter(sites[j]));
 double base=extras(g.count,f,r,0,0),pf=f?.63:0,pr=r?.63:0;
 for(int l=0;l<ns;l++){
  int s=starts[l],b=sites[0];vector<int>parent;auto dist=g.wave(s,&parent);
  if(dist[b]<=0||find(sites,sites+m,s)!=sites+m)return 0;
  int d=dist[b],rank=0;
  for(int p=0;p<g.n;p++)if(dist[p]>=0 && (dist[p]<d || (dist[p]==d && (p%w<b%w || (p%w==b%w&&p/w<b/w)))))rank++;
  vector<int>path;for(int p=b;p>=0;p=parent[p])path.push_back(p);reverse(path.begin(),path.end());
  array<vector<double>,3> origin={origins(path,g.n,.14,.66),origins(path,g.n,.12,.35),origins(path,g.n,.44,.67)};
  vector<array<double,3>> seed(m);
  for(int j=1;j<m;j++){
   int dst=sites[j];
   for(int phase=0;phase<3;phase++){
    double mass=0;for(int o:path)if(origin[phase][o]>0)
     mass+=origin[phase][o]*walk[j][o]*g.deg[dst]/g.deg[o];
    seed[j][phase]=mass+origin[phase][dst]*(walk[j][s]+walk[j][b]);
   }
  }
  double* a=prob+l*m*m;fill(a,a+m*m,0.);a[0]=(1-pf)*(1-pr);
  for(int i=1;i<m;i++){
   bool fuel=types[i]==1;
   double single=fuel?pf*(1-pr):pr*(1-pf);
   a[i*m]=single*seed[i][0]*exp(extras(g.count,f,r,fuel,!fuel)-base);
   for(int j=1;j<m;j++)if(types[j]!=types[i]){
    double second=seed[j][2]+origin[2][sites[j]]*walk[j][sites[i]];
    a[i*m+j]=.5*pf*pr*seed[i][1]*second*exp(extras(g.count,f,r,1,1)-base);
   }
  }
  double total=0;for(int i=0;i<m*m;i++)total+=a[i];
  for(int i=0;i<m*m;i++)a[i]/=total;
  double* z=facts+7*l;z[0]=far_prob(g.count,rank);z[1]=base+log(total);z[2]=base-log(g.count-1.);
  z[3]=g.count;z[4]=d;z[5]=rank;z[6]=base;
 }
 return 1;
}
