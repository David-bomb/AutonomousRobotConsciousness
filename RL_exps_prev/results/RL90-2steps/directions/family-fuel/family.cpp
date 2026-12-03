// Public encoder and physical training sampler. The public API never accepts a hidden layout.
#include "spatial_ref.cpp"
#include <queue>
#include <string>
#include <numeric>
#include <memory>
namespace fuel {
using namespace std;
constexpr int G=36,A=24,IN=dims+G+8*A,REC=IN+8,INF=240;
using I=vector<int>;using E=vector<array<int,8>>;
E graph(const string&m,int w,int h,int mode){
    auto pass=[&](int p){char c=m[p];if(c=='#')return false;if(c!='?')return true;if(!mode)return false;return mode!=2||(p%w)%2||(p/w)%2;};
    E e(w*h);for(auto&x:e)x.fill(-1);
    for(int y=1;y<h-1;y++)for(int x=1;x<w-1;x++){int p=x+w*y;if(!pass(p))continue;
        for(int a=0;a<8;a++){int xx=x+dx[a],yy=y+dy[a];if(xx<=0||yy<=0||xx>=w-1||yy>=h-1)continue;
            if(pass(xx+w*yy)&&pass(xx+w*y)&&pass(x+w*yy))e[p][a]=xx+w*yy;}}
    return e;
}
I bfs(const E&e,const I&sites){I dist(e.size(),INF),q=sites;for(int s:sites)dist[s]=0;for(size_t i=0;i<q.size();i++){int p=q[i];for(int n:e[p])if(n>=0&&dist[n]>dist[p]+1){dist[n]=dist[p]+1;q.push_back(n);}}return dist;}
I weighted(const E&e,const string&m,const I&sites){I d(e.size(),INF);array<I,INF>work;for(int s:sites){d[s]=0;work[0].push_back(s);}for(int cost=0;cost<INF;cost++)for(int p:work[cost]){
    if(d[p]!=cost)continue;for(int n:e[p])if(n>=0){int k=cost+1+((m[n]=='?'||m[p]=='?')?2:0);if(k<d[n]){d[n]=k;work[k].push_back(n);}}}return d;}
int pack(int v){return clamp(v+100,0,255);}
struct Board{
    string m;int w,h,goal;array<int,5>s;E legal;array<I,10>d;int groups[G]{};
    Board(const string&mem,int W,int H,const int*sites):m(mem),w(W),h(H),goal(sites[4]){
        copy(sites,sites+5,s.begin());legal=graph(m,w,h,0);auto open=graph(m,w,h,1),lattice=graph(m,w,h,2);I f{s[0],s[1]},r{s[2],s[3]};
        d[0]=bfs(legal,f);d[1]=bfs(open,f);d[2]=bfs(lattice,f);d[3]=weighted(open,m,f);d[4]=weighted(lattice,m,f);
        d[5]=bfs(legal,r);d[6]=bfs(open,r);d[7]=bfs(lattice,r);d[8]=bfs(open,{s[0]});d[9]=bfs(open,{s[1]});
        int seen[4]{},floor[4]{},degrees[5]{},all=0,vcount=0,edges=0,components=0,r3=0,s3=0,straight=0,corner=0;I flags(w*h);
        for(int y=1;y<h-1;y++)for(int x=1;x<w-1;x++){int p=x+w*y;if(m[p]=='?')continue;all++;int t=2*(y&1)+(x&1);seen[t]++;floor[t]+=m[p]!='#';
            if(m[p]!='#'){vcount++;for(int a=0;a<2;a++)edges+=legal[p][a]>=0;}
            if(t==3&&m[p]!='#'){int deg=0;bool full=true;for(int a=0;a<4;a++){int q=p+dx[a]+w*dy[a];full&=m[q]!='?';deg+=m[q]!='#';}if(full){degrees[deg]++;if(deg==2){if((legal[p][0]>=0)==(legal[p][2]>=0))straight++;else corner++;}}}
            if(t==0&&m[p]!='#'){s3++;int exits=0;for(int a=0;a<4;a++)exits+=legal[p][a]>=0;r3+=exits>=3;}}
        for(int p=0;p<w*h;p++)if(m[p]!='?'&&m[p]!='#'&&!flags[p]){components++;I q{p};flags[p]=1;for(size_t i=0;i<q.size();i++)for(int a=0;a<4;a++){int n=legal[q[i]][a];if(n>=0&&!flags[n]){flags[n]=1;q.push_back(n);}}}
        int k=0;for(int j=0;j<4;j++){groups[k++]=min(126,seen[j]);groups[k++]=100*floor[j]/max(1,seen[j]);}
        int nd=accumulate(degrees,degrees+5,0);for(int z:degrees)groups[k++]=100*z/max(1,nd);
        for(int z:{nd,straight,corner,components,max(0,edges-vcount+components),100*all/(w*h),100*r3/max(1,s3),w,h})groups[k++]=min(126,z);
    }
};
void observation(const string&m,int w,int h,int p,const int*s,const int*now,const int*prev,int last,int f,int hp,unsigned char*out,int*perm){
    encode(m.data(),w,h,p,s,now,prev,last==8?0:dx[last],last==8?0:dy[last],f,hp,0,out,perm);
    static thread_local unique_ptr<Board>b;if(!b||b->m!=m||b->goal!=s[4]||b->w!=w)b=make_unique<Board>(m,w,h,s);
    int g[G];copy(b->groups,b->groups+G,g);int k=22;
    for(int j=0;j<8;j++)g[k++]=min(110,b->d[j][p]);
    g[k++]=clamp(f-now[0],-55,100);g[k++]=clamp(2*hp-1-now[1],-55,110);g[k++]=now[0];g[k++]=now[1];g[k++]=min(f,2*hp-1);g[k++]=int(count_if(b->legal[p].begin(),b->legal[p].end(),[](int q){return q>=0;}));
    for(int i=0;i<G;i++)out[dims+i]=pack(g[i]);
    for(int a=0;a<8;a++){auto*z=out+dims+G+perm[a]*A;fill(z,z+A,100);int q=b->legal[p][a];if(q<0)continue;z[0]=101;
        for(int j=0;j<10;j++)z[1+j]=pack(clamp(b->d[j][p]-b->d[j][q],-4,4));
        z[11]=pack(clamp(min(b->d[0][q],150)-now[0],-10,75));z[12]=pack(clamp(now[0]-b->d[1][q],-15,70));z[13]=pack(clamp(now[0]-b->d[2][q],-15,70));
        bool back=last<8&&dx[a]==-dx[last]&&dy[a]==-dy[last];z[14]=pack(back);z[15]=pack(back&&prev[0]>=0?now[0]-prev[0]:0);z[16]=pack(back&&prev[1]>=0?now[1]-prev[1]:0);
        int novelty=0,degree=0;for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++)novelty+=m[q+i+j*w]=='?';for(int n:b->legal[q])degree+=n>=0;
        z[17]=pack(novelty);z[18]=pack(degree);z[19]=pack(int(q==s[0]||q==s[1]));z[20]=pack(int(q==s[2]||q==s[3]));
        z[21]=pack(int(b->d[0][p]==now[0]&&b->d[0][q]<now[0]));z[22]=pack(int(b->d[0][q]==now[0]-1));z[23]=pack(int(b->d[1][q]<=now[0]-1));}
}
}
extern "C" __declspec(dllexport) void fuel_input(const char*mem,int w,int h,int p,const int*s,const int*now,const int*prev,int last,int f,int hp,unsigned char*out,int*perm){fuel::observation(string(mem,w*h),w,h,p,s,now,prev,last,f,hp,out,perm);}
extern "C" __declspec(dllexport) int fuel_samples(const char*raw,int w,int h,int initial_f,int initial_h,const unsigned char*actions,int length,int urgent,int kind,unsigned seed,int maxrows,unsigned char*out,int*meta){
    using namespace fuel;string full(raw,w*h);int s[5]={},nf=0,nr=2,start=-1;for(int p=0;p<w*h;p++){if(full[p]=='A'){start=p;full[p]='.';}else if(full[p]=='F')s[nf++]=p;else if(full[p]=='R')s[nr++]=p;else if(full[p]=='B')s[4]=p;}
    E edge=graph(full,w,h,0);I d0=bfs(edge,{s[0],s[1]}),d1=bfs(edge,{s[2],s[3]}),dg=bfs(edge,{s[4]});mt19937 rng(seed);int count=0;
    int trips=length?1:7;for(int tr=0;tr<trips&&count<maxrows;tr++){string m(w*h,'?');for(int i=0;i<4;i++)m[s[i]]=i<2?'F':'R';int p=start,last=8,f=initial_f,hp=initial_h,prev[2]={-1,-1},tf=0,rr=0;
        int limit=length?length:185;int cap=length?maxrows:min(maxrows,count+maxrows/trips);for(int step=0;step<limit&&p!=s[4]&&f>0&&hp>0;step++){
            for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++)m[p+i+j*w]=full[p+i+j*w];int now[2]={d0[p],d1[p]};int legal=0;for(int n:edge[p])legal+=n>=0;
            int a=-1;if(length)a=actions[step];else{int mode=tr%6;const I*target=&d0;if(mode==1)target=&d1;else if(mode==2)target=&dg;else if(mode==3)target=(f-d0[p]<2*hp-1-d1[p])?&d0:&d1;else if(mode==4)target=((step/13)%2)?&d0:&d1;else if(mode==5)target=(tf?&dg:&d0);
                if((*target)[p]==0)target=target==&d0?&d1:&d0;bool explore=rng()%100<unsigned(tr==6?70:tr==2?13:23);double best=-1000;
                for(int i=0;i<8;i++){int n=edge[p][i];if(n<0)continue;double score=(rng()%1000)/1000.+(explore?0.:2.4*((*target)[p]-(*target)[n]));if(explore&&last<8&&dx[i]==-dx[last]&&dy[i]==-dy[last])score-=.75;if(score>best){best=score;a=i;}}}
            int slack=f-now[0];bool critical=slack>=-2&&slack<=9;bool hard=urgent>=0&&step<=urgent&&urgent-step<31;
            unsigned frac=length?(hard?100:critical?78:legal>2?22:5):(critical?76:legal>2?37:12);
            int reserve=length&&urgent>=0&&step<urgent?(urgent-step>30?18:1):0;
            if(count<cap-reserve&&now[0]>0&&legal>1&&(step==urgent||rng()%100<frac)){
                auto z=out+count*REC;int perm[8];observation(m,w,h,p,s,now,prev,last,f,hp,z,perm);
                for(int j=0;j<8;j++)z[IN+perm[j]]=edge[p][j]<0?3:static_cast<uint8_t>(d0[edge[p][j]]-now[0]+1);
                int row[]={step,p,f,hp,now[0],now[1],prev[0],prev[1],a<0?8:perm[a],legal,tf,rr,tr,step==urgent,kind,last};copy(row,row+16,meta+count*16);count++;}
            if(!length&&count>=cap)break;if(a<0||a>=8)break;int n=edge[p][a];prev[0]=now[0];prev[1]=now[1];last=n<0?8:a;if(n>=0)p=n;--f;if(step%2)--hp;
            if(n>=0&&p==s[4])break;if(n>=0&&full[p]=='F'){f=100;tf++;}if(n>=0&&full[p]=='R'){hp=100;rr++;}
        }
    }return count;
}
