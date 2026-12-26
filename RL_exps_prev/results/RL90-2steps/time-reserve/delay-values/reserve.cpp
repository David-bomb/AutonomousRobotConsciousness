// Exact train-only service graph and a separate encoder accepting only ordinary observations.
#include "reference_fuel.cpp"
#include <functional>
namespace reserve {
using namespace std;using fuel::I;using fuel::E;
constexpr int K=11, delays[K]={0,1,2,4,6,8,12,16,24,32,48};
constexpr int INF=100000000, G2=65,A2=40,WIDTH=fuel::IN+dims+8+G2+8*A2;
struct Teacher{
    string map;int w,h,start=-1;array<int,5>s{};E edge;I type,df,dr,dg;array<vector<array<int,2>>,5> legs;array<int,801> dp;
    int state(int j,int other,int ph)const{return ((j*100+clamp(other,1,100)-1)*2+ph);}
    Teacher(string src,int W,int H):map(src),w(W),h(H),type(w*h,-1){int nf=0,nr=2;for(int p=0;p<w*h;p++){
        char c=map[p];if(c=='A'){start=p;map[p]='.';}else if(c=='F')s[nf++]=p;else if(c=='R')s[nr++]=p;else if(c=='B')s[4]=p;}
        for(int j=0;j<5;j++)type[s[j]]=j;edge=fuel::graph(map,w,h,0);df=fuel::bfs(edge,{s[0],s[1]});dr=fuel::bfs(edge,{s[2],s[3]});dg=fuel::bfs(edge,{s[4]});
        for(int j=0;j<5;j++){auto&ds=legs[j];ds.assign(w*h,{INF,INF});I queue;for(int q:edge[s[j]])if(q>=0){ds[q][1]=1;queue.push_back(2*q+1);}
            for(size_t n=0;n<queue.size();n++){int p=queue[n]/2,ph=queue[n]%2;if(type[p]>=0)continue;for(int q:edge[p])if(q>=0&&ds[q][1-ph]==INF){ds[q][1-ph]=ds[p][ph]+1;queue.push_back(2*q+1-ph);}}}
        array<vector<pair<int,int>>,801>rev;for(int j=0;j<4;j++)for(int o=1;o<=100;o++)for(int ph=0;ph<2;ph++){
            int from=state(j,o,ph),f=j<2?100:o,hp=j<2?o:100;contacts(s[j],f,hp,ph,[&](int to,int cost){rev[to].emplace_back(from,cost);});}
        dp.fill(INF);dp[800]=0;using P=pair<int,int>;priority_queue<P,vector<P>,greater<P>> pq;pq.push({0,800});while(!pq.empty()){auto [d,i]=pq.top();pq.pop();if(d!=dp[i])continue;for(auto [j,c]:rev[i])if(dp[j]>d+c){dp[j]=d+c;pq.push({d+c,j});}}
    }
    template<class Fn>void contacts(int p,int f,int hp,int ph,Fn callback)const{
        int budget=min(f,2*hp-ph);for(int j=0;j<5;j++)for(int odd=0;odd<2;odd++){
            int l=legs[j][p][odd];if(l>budget)continue;if(j==4){callback(800,l);continue;}int other=j<2?hp-(ph+l)/2:f-l;if(other>0)callback(state(j,other,(ph+l)&1),l);}}
    int remain(int p,int f,int hp,int ph)const{if(p==s[4])return 0;if(min(f,hp)<=0)return INF;
        int j=type[p];if(j>=0&&((j<2&&f==100)||(j>=2&&hp==100)))return dp[state(j,j<2?hp:f,ph)];
        int val=INF;contacts(p,f,hp,ph,[&](int to,int c){val=min(val,c+dp[to]);});return val;}
    int after(int p,int a,int f,int hp,int step,int limit,int k)const{
        int q=edge[p][a],hwait=hp-((step&1)+k)/2;if(q<0||f<=k||hwait<=0||step+k>=limit)return INF;
        int t=step+k+1,hnext=hwait-(t%2==0),fnext=f-k-1,j=type[q];if(j==4)return k+1;if(j==0||j==1)fnext=100;if(j==2||j==3)hnext=100;
        int rest=remain(q,fnext,hnext,t&1);return rest<INF&&t+rest<=limit?k+1+rest:INF;}
};
struct PublicGraph{
    string mem;int w,h,goal;E known;array<array<I,5>,4>d;array<int,5>s;
    PublicGraph(string m,int W,int H,const int*sites):mem(m),w(W),h(H),goal(sites[4]){copy(sites,sites+5,s.begin());known=fuel::graph(m,w,h,0);auto op=fuel::graph(m,w,h,1),lat=fuel::graph(m,w,h,2);
        for(int j=0;j<5;j++){d[0][j]=fuel::bfs(op,{s[j]});d[1][j]=fuel::bfs(lat,{s[j]});d[2][j]=fuel::weighted(op,m,{s[j]});d[3][j]=fuel::bfs(known,{s[j]});}}
    int estimate(int a,int b,int c,int q,int m,int f,int hp,int df,int dr)const{
        int seq[3]={a,b,c},at=q,ft=f-1,ht=2*hp-2,startF=1,startH=1,v=140;
        for(int j:seq){if(j<0)continue;int d0=d[m][j][at];if(at==q&&startF&&startH&&j!=4)d0=max(d0,(j<2?df:dr)-1);
            ft-=d0;ht-=d0;v=min(v,min(ft,ht));if(j==4)break;if(j<2){ft=100;startF=0;}else {ht=199;startH=0;}at=s[j];}
        return clamp(v,-70,100);}
};
void frame(const string&memory,int w,int h,int pos,const int*sites,const int*now,const int*prev,int last,int f,int hp,unsigned char*x,int*perm){
    fuel::observation(memory,w,h,pos,sites,now,prev,last,f,hp,x,perm);int rperm[8];encode(memory.data(),w,h,pos,sites,now,prev,last<8?dx[last]:0,last<8?dy[last]:0,f,hp,1,x+fuel::IN,rperm);auto mapr=x+fuel::IN+dims;for(int a=0;a<8;a++)mapr[perm[a]]=rperm[a];
    static thread_local unique_ptr<PublicGraph>b;if(!b||b->mem!=memory||b->w!=w||b->goal!=sites[4])b=make_unique<PublicGraph>(memory,w,h,sites);
    array<int,5>order{0,1,2,3,4};auto taxi=[&](int j){return abs(pos%w-sites[j]%w)+abs(pos/w-sites[j]/w);};if(taxi(1)<taxi(0))swap(order[0],order[1]);if(taxi(3)<taxi(2))swap(order[2],order[3]);
    auto g=mapr+8;int n=0;auto put=[&](int val){g[n++]=fuel::pack(clamp(val,-80,145));};for(int m=0;m<4;m++)for(int j:order)put(b->d[m][j][pos]);for(int m=0;m<3;m++)for(int i=0;i<5;i++)for(int j=i+1;j<5;j++)put(b->d[m][order[i]][sites[order[j]]]);
    for(int j:order)put(taxi(j));for(int j:order)put(max(abs(pos%w-sites[j]%w),abs(pos/w-sites[j]/w)));for(int j:order){int passed=0;for(int y=-1;y<=1;y++)for(int i=-1;i<=1;i++)passed+=memory[sites[j]+y*w+i]!='?';put(passed);}
    for(int a=0;a<8;a++){auto out=g+G2+perm[a]*A2;fill(out,out+A2,100);int q=b->known[pos][a];if(q<0)continue;int k=0;for(int m=0;m<4;m++)for(int j:order)out[k++]=fuel::pack(clamp(b->d[m][j][pos]-b->d[m][j][q],-7,7));
        for(int j:order)out[k++]=fuel::pack(clamp(b->d[0][j][q]-(j<2?now[0]:j<4?now[1]:f),-70,100));
        for(int m=0;m<3;m++)for(int j:order){int best=b->estimate(j,j==4?-1:4,-1,q,m,f,hp,now[0],now[1]);if(j<4)for(int t=j<2?2:0;t<(j<2?4:2);t++)best=max(best,b->estimate(j,t,4,q,m,f,hp,now[0],now[1]));out[k++]=fuel::pack(best);}}
}
}
extern "C" __declspec(dllexport) void delay_input(const char*m,int w,int h,int p,const int*s,const int*now,const int*prev,int last,int f,int hp,unsigned char*x,int*perm){reserve::frame(string(m,w*h),w,h,p,s,now,prev,last,f,hp,x,perm);}
extern "C" __declspec(dllexport) void delay_oracle(const char*raw,int w,int h,int p,int f,int hp,int step,int lim,int*out){using namespace reserve;static thread_local string last;static thread_local unique_ptr<Teacher>t;string m(raw,w*h);if(!t||m!=last||t->w!=w){t=make_unique<Teacher>(m,w,h);last=m;}for(int a=0;a<8;a++)for(int j=0;j<K;j++)out[a*K+j]=t->after(p,a,f,hp,step,lim,delays[j]);}
#ifdef RESERVE_SNAPSHOTS
thread_local char* archive_mem=nullptr;thread_local int* archive_perm=nullptr;
#endif
extern "C" __declspec(dllexport) int delay_samples(const char*raw,int w,int h,int fi,int hi,const unsigned char*actions,int len,int urgent,unsigned seed,int cap,unsigned char*out,unsigned short*ys,int*meta){
    using namespace reserve;Teacher t(string(raw,w*h),w,h);mt19937 rng(seed);int used=0;
    int trips=len?1:4,limit=8*w*h;
    for(int tr=0;tr<trips;tr++){string m(w*h,'?');for(int j=0;j<4;j++)m[t.s[j]]=j<2?'F':'R';
        int p=t.start,f=fi,hp=hi,pr[2]={-1,-1},last=8,nf=0,nr=0,from=used,stop=len?len:210;
        vector<int>vis(w*h);int quota=len?cap:cap/trips;
        for(int step=0;step<stop&&p!=t.s[4]&&f>0&&hp>0;step++){
            for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++)m[p+i+j*w]=t.map[p+i+j*w];vis[p]++;
            int now[2]={t.df[p],t.dr[p]},cost[8],mask=0,viable=0,deg=0,best=INF,hiCost=0,a=-1;
            for(int i=0;i<8;i++){cost[i]=t.after(p,i,f,hp,step,limit,0);if(t.edge[p][i]<0)continue;mask|=1<<i;deg++;viable+=cost[i]<INF;best=min(best,cost[i]);hiCost=max(hiCost,cost[i]);}
            if(len)a=actions[step];else {const I*target=(tr==0?&t.dg:tr==1?(nf?&t.dg:&t.df):tr==2?(nr?&t.df:&t.dr):&t.dg);
                bool efficient=tr==0||(tr==3&&step%35<18);bool random=rng()%100<unsigned(tr==0?7:tr==1?27:tr==2?25:45);
                double highest=-1e9;for(int i=0;i<8;i++)if(mask&(1<<i)){int q=t.edge[p][i];double score=(rng()%100)/100.0;
                    if(!random){if(efficient&&best<INF)score+=cost[i]==best?5.0:cost[i]<INF?2.0:0.;else score+=2.4*((*target)[p]-(*target)[q]);}
                    else score-=.4*min(3,vis[q]);if(score>highest){highest=score;a=i;}}}
            if(a<0||a>7)break;
            bool important=len&&urgent>=0&&abs(step-urgent)<=5;
            bool valid=(mask&(1<<a))!=0;
            bool mixed=viable>0&&viable<deg;
            int chance=len?(mixed?95:viable?39:14):(mixed?90:viable?18:5);
            bool stage=len||tr==0||tr==1&&step>=max(0,fi-t.df[t.start]-8)||tr==2&&(nf+nr>0||step>30)||tr==3&&step>15;
            bool keep=len?important||(stage&&rng()%100<unsigned(chance)):(stage&&rng()%100<unsigned(chance));
            if(len&&urgent>=0&&step<urgent-5&&used-from>=quota-12)keep=false;
            if(keep&&used-from<quota&&used<cap&&deg>=2){
                int perm[8];frame(m,w,h,p,t.s.data(),now,pr,last,f,hp,out+used*WIDTH,perm);
#ifdef RESERVE_SNAPSHOTS
                if(archive_mem){copy(m.begin(),m.end(),archive_mem+used*w*h);copy(perm,perm+8,archive_perm+used*8);}
#endif
                unsigned short* row=ys+used*8;int legalc=0;for(int i=0;i<8;i++){int b=0;for(int j=0;j<K;j++)if(t.after(p,i,f,hp,step,limit,delays[j])<INF)b|=1<<j;row[perm[i]]=b;if(mask&(1<<i))legalc|=1<<perm[i];}
                int me[18]={step,p,f,hp,now[0],now[1],pr[0],pr[1],perm[a],legalc,nf,nr,tr,important,last,best,viable,deg};copy(me,me+18,meta+used*18);used++;}
            if(used-from>=quota)break;pr[0]=now[0];pr[1]=now[1];last=valid?a:8;if(valid)p=t.edge[p][a];f--;hp-=((step+1)%2==0);
            if(valid&&t.type[p]>=0&&t.type[p]<2){nf++;f=100;}else if(valid&&t.type[p]>=2&&t.type[p]<4){nr++;hp=100;}
        }
    }return used;
}
#ifdef RESERVE_SNAPSHOTS
extern "C" __declspec(dllexport) int delay_snapshots(const char*raw,int w,int h,int fi,int hi,unsigned seed,int cap,unsigned char*out,unsigned short*ys,int*meta,char*mem,int*perm){archive_mem=mem;archive_perm=perm;int n=delay_samples(raw,w,h,fi,hi,nullptr,0,-1,seed,cap,out,ys,meta);archive_mem=nullptr;archive_perm=nullptr;return n;}
#endif
