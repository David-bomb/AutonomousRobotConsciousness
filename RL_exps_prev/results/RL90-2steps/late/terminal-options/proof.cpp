// Optimistic completion with lower distance floors from revealed-road upper distances.
#include "routes.cpp"
namespace {
using A5=array<int,5>;
bool room_can(const string&m,int w,int h,int x,int y){
    for(int cy=3;cy<h-3;cy+=4)if(abs(cy-y)<=1)for(int cx=3;cx<w-3;cx+=4)if(abs(cx-x)<=2){
        int rad=max(1,abs(cx-x));bool ok=true;for(int yy=cy-1;yy<=cy+1;yy++)for(int xx=cx-rad;xx<=cx+rad;xx++)ok&=m[yy*w+xx]!='#';if(ok)return true;
    }return false;
}
struct OpenGraph{
    string m;int w,h,goal;Edges open,known;array<int,5> sites{};array<D,5> upper,lower;
    OpenGraph(const char*raw,int W,int H,int g):m(raw),w(W),h(H),goal(g){string optimistic=completion(m,w,h,g,-2),visible=completion(m,w,h,g,-1);sites[0]=g;int f=1,r=3;
        for(int p=0;p<w*h;p++){if(m[p]=='F')sites[f++]=p;if(m[p]=='R')sites[r++]=p;int x=p%w,y=p/w;
            if(x>0&&x<w-1&&y>0&&y<h-1&&!(x&1)&&!(y&1)&&m[p]=='?'&&p!=g){
                bool loop=(m[p-1]!='#'&&m[p+1]!='#')||(m[p-w]!='#'&&m[p+w]!='#');if(!loop&&!room_can(m,w,h,x,y))optimistic[p]='#';}}
        optimistic[g]='.';open=edges(optimistic,w,h);known=edges(visible,w,h);for(int i=0;i<5;i++){lower[i]=bfs(open,sites[i]);upper[i]=bfs(known,sites[i]);}
    }
};
D tightened(const OpenGraph&b,int j,const D&from,const D&prior,int distance,int previous){
    int V=b.w*b.h;D lower(V);
    for(int n=0;n<V;n++)lower[n]=max({b.lower[j][n],distance-from[n],previous-prior[n]});
    // True distances dominate each floor. Each true path is present in the open
    // supergraph; traversal takes at least one step and must also respect the floor.
    D out(V,INF);using Item=pair<int,int>;priority_queue<Item,vector<Item>,greater<Item>>q;int s=b.sites[j];out[s]=0;q.push({0,s});
    while(!q.empty()){auto [d,p]=q.top();q.pop();if(d!=out[p])continue;for(int n:b.open[p])if(n>=0){int z=max(d+1,lower[n]);if(z<out[n]){out[n]=z;q.push({z,n});}}}return out;
}
bool possible(const A5&first,const array<A5,5>&links,int fuel,int hp,int on){
    if(on==0)return true;if(on==1||on==2)fuel=100;if(on==3||on==4)hp=200;if(min(fuel,hp)<=0)return false;
    struct Node{int at,f,h;};vector<Node> q{{-1,fuel,hp}};array<vector<pair<int,int>>,5> best;
    for(size_t k=0;k<q.size();k++){auto[at,f,h]=q[k];auto&d=at<0?first:links[at];if(d[0]<=min(f,h))return true;
        for(int j=1;j<5;j++)if(j!=at&&d[j]>0&&d[j]<=min(f,h)){int nf=j<3?100:f-d[j],nh=j<3?h-d[j]:200;if(min(nf,nh)<=0)continue;
            if(any_of(best[j].begin(),best[j].end(),[&](auto ab){return ab.first>=nf&&ab.second>=nh;}))continue;
            auto&v=best[j];v.erase(remove_if(v.begin(),v.end(),[&](auto ab){return nf>=ab.first&&nh>=ab.second;}),v.end());v.push_back({nf,nh});q.push_back({j,nf,nh});}}
    return false;
}
}
extern "C" __declspec(dllexport) void retained(const char*m,int w,int h,int p,int goal,int old,int fuel,int health,int df,int dr,int pf,int pr,int*out){
    thread_local unique_ptr<OpenGraph>b;if(!b||b->m!=m||b->goal!=goal||b->w!=w)b=make_unique<OpenGraph>(m,w,h,goal);
    D known=bfs(b->known,p),prior=old>=0?bfs(b->known,old):D(w*h,INF);array<D,5>dist;dist[0]=b->lower[0];
    for(int j=1;j<5;j++)dist[j]=tightened(*b,j,known,prior,j<3?df:dr,j<3?pf:pr);
    array<A5,5> links;for(int i=0;i<5;i++)for(int j=0;j<5;j++)links[i][j]=max(dist[j][b->sites[i]],dist[i][b->sites[j]]);
    fill(out,out+8*12,0);int delay[]={0,1,2,4,8,12};
    for(int a=0;a<8;a++){int n=b->known[p][a];if(n<0)continue;int*z=out+12*a;z[0]=1;A5 ds;int at=-1;
        for(int j=0;j<5;j++){ds[j]=dist[j][n];if(n==b->sites[j])at=j;}
        for(int i=0;i<6;i++)z[i+1]=possible(ds,links,fuel-1-delay[i],2*health-1-delay[i],at);
        z[7]=ds[0];z[8]=min(ds[1],ds[2]);z[9]=min(ds[3],ds[4]);z[10]=min(b->upper[1][n],b->upper[2][n]);z[11]=min(b->upper[3][n],b->upper[4][n]);}
}
