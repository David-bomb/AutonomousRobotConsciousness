// Train-only goal distance and direction labels; goal input has F/R gauges and no goal range.
#include "spatial.cpp"
namespace {
int goal_input(const char* board,int w,int h,int pos,const int* sites,const int* now,const int* prev,
               int lastx,int lasty,int fuel,int hp,uint8_t* dst,int* perm){
    int x=pos%w,y=pos/w,g=sites[4],gx=g%w-x,gy=g/w-y;
    bool flip=abs(gx)<abs(gy);int sx=(flip?gy:gx)<0?-1:1,sy=(flip?gx:gy)<0?-1:1;
    auto tx=[&](int i,int j){return (flip?j:i)*sx;};
    auto ty=[&](int i,int j){return (flip?i:j)*sy;};
    for(int a=0;a<8;++a)for(int b=0;b<8;++b)if(tx(dx[a],dy[a])==dx[b]&&ty(dx[a],dy[a])==dy[b])perm[a]=b;
    for(int j=-radius;j<=radius;j++)for(int i=-radius;i<=radius;i++){
        int xx=x+i,yy=y+j,p=yy*w+xx;bool outside=xx<0||xx>=w||yy<0||yy>=h;
        int c=outside?3:board[p]=='?'?0:board[p]=='#'?1:2;
        if(!outside){if(p==g)c=6;else if(p==sites[0]||p==sites[1])c=4;else if(p==sites[2]||p==sites[3])c=5;}
        dst[(radius+ty(i,j))*side+radius+tx(i,j)]=uint8_t(c);
    }
    uint8_t* v=dst+side*side;int n=0;auto put=[&](int a){v[n++]=uint8_t(clamp(100+a,0,255));};
    auto taxi=[&](int p){return abs(p%w-x)+abs(p/w-y);};
    for(int k=0;k<5;++k){
        int idx=k;if(k<4&&taxi(sites[k/2*2+1])<taxi(sites[k/2*2]))idx=k^1;
        int p=sites[idx];put(tx(p%w-x,p/w-y));put(ty(p%w-x,p/w-y));
    }
    put(now[0]);put(now[1]);put(prev[0]>=0?prev[0]-now[0]:3);put(prev[1]>=0?prev[1]-now[1]:3);
    put(tx(lastx,lasty));put(ty(lastx,lasty));put(flip?y%2:x%2);put(flip?x%2:y%2);
    put(flip?(sx<0?h-1-y:y):(sx<0?w-1-x:x));put(flip?(sy<0?w-1-x:x):(sy<0?h-1-y:y));
    put(flip?h:w);put(flip?w:h);put(fuel);put(hp);put(0);put(taxi(g));return n;
}
}
extern "C" __declspec(dllexport) void goal_observation(const char* board,int w,int h,int pos,const int* sites,
    const int* now,const int* prev,int lastx,int lasty,int fuel,int hp,uint8_t* dst,int* perm){
    goal_input(board,w,h,pos,sites,now,prev,lastx,lasty,fuel,hp,dst,perm);
}
extern "C" __declspec(dllexport) int goal_samples(const char* grid,int w,int h,int fuel,int health,uint32_t seed,int maxrows,uint8_t* out){
    int n=w*h,p0=-1,sites[5]{},nf=0,nr=2;
    vector<array<int,8>> adj(n);
    for(int p=0;p<n;++p){
        adj[p].fill(-1);char c=grid[p];if(c=='#')continue;
        if(c=='A')p0=p;if(c=='B')sites[4]=p;if(c=='F')sites[nf++]=p;if(c=='R')sites[nr++]=p;
        for(int a=0;a<8;a++){int v=p+dx[a]+dy[a]*w;
            if(grid[v]!='#'&&grid[p+dx[a]]!='#'&&grid[p+w*dy[a]]!='#')adj[p][a]=v;}
    }
    array<vector<int>,5> d;
    for(int t=0;t<5;++t){d[t].assign(n,20000);vector<int> q{sites[t]};d[t][sites[t]]=0;
        for(size_t j=0;j<q.size();++j)for(int v:adj[q[j]])if(v>=0&&d[t][v]>d[t][q[j]]+1){d[t][v]=d[t][q[j]]+1;q.push_back(v);}
    }
    auto nearest=[&](int k,int p){return min(d[2*k][p],d[2*k+1][p]);};
    vector<int> ordered;for(int p=0;p<n;++p)if(grid[p]!='#')ordered.push_back(p);
    sort(ordered.begin(),ordered.end(),[&](int a,int b){return d[4][a]<d[4][b];});
    vector<float> questions(n);
    for(int p:ordered)if(d[4][p]){
        float best=1.e6;int degree=0,good=0,misleading=0;
        int g=sites[4];auto taxi=[&](int u){return abs(u%w-g%w)+abs(u/w-g/w);};
        for(int v:adj[p])if(v>=0){++degree;if(d[4][v]<d[4][p]){++good;best=min(best,questions[v]);}
            else misleading+=(taxi(v)<=taxi(p));}
        questions[p]=best+float(min(2.,(.45*max(0,degree-good-1)+.25*min(misleading,max(0,degree-good-1)))/max(1,good)));
    }
    mt19937 rng(seed);int used=0;
    for(int episode=0;episode<6 && used<maxrows;++episode){
        vector<char> memory(n,'?');for(int i=0;i<4;++i)memory[sites[i]]=i<2?'F':'R';
        int p=p0,f=fuel,hp=health,last=-1,prev[2]={-1,-1},cap=min(used+maxrows/6,maxrows);
        bool got_f=false,got_r=false;
        for(int step=0;step<180 && p!=sites[4] && min(f,hp)>0 && used<cap;++step){
            for(int j=-1;j<=1;++j)for(int i=-1;i<=1;++i){
                int z=p+i+j*w;memory[z]=grid[z]=='A'?'.':grid[z];}
            int now[2]={nearest(0,p),nearest(1,p)};
            int degree=0;for(int v:adj[p])degree+=v>=0;
            bool direct=got_f||got_r;
            if(degree>1 && rng()%100<(direct?(degree>2?95:33):(degree>2?42:10))){
                uint8_t* row=out+used*(dims+10);int perm[8];
                goal_input(memory.data(),w,h,p,sites,now,prev,last<0?0:dx[last],last<0?0:dy[last],f,hp,row,perm);
                for(int a=0;a<8;++a){int v=adj[p][a];row[dims+perm[a]]=v<0?3:d[4][v]-d[4][p]+1;}
                row[dims+8]=uint8_t(min(255,d[4][p]));row[dims+9]=uint8_t(min(255,int(round(4*questions[p]))));++used;
            }
            int target=4;
            if(!direct||episode==1||episode==4){
                int first=(episode%3==0?0:episode%3==1?1:int(2*hp-now[1]<f-now[0]));
                if(!got_f&&!got_r)target=first;
                else if(episode==1 && !got_f)target=0;
                else if(episode==4 && !got_r)target=1;
            }
            if(target<2)target=2*target+(d[2*target+1][p]<d[2*target][p]);
            if(d[target][p]==0)target=4;
            int choice=-1;float high=-1.e9;bool probe=rng()%100<(direct?20:15);
            for(int a=0;a<8;++a)if(adj[p][a]>=0){
                int v=adj[p][a];float z=(probe?0.f:2.f*(d[target][p]-d[target][v]))+(rng()%1000)/1000.f;
                if(probe&&last>=0&&dx[last]==-dx[a]&&dy[last]==-dy[a])z-=.65f;
                if(z>high){high=z;choice=a;}
            }
            if(choice<0)break;
            prev[0]=now[0];prev[1]=now[1];p=adj[p][choice];last=choice;--f;if(step%2)--hp;
            if(grid[p]=='F'){f=100;got_f=true;}
            if(grid[p]=='R'){hp=100;got_r=true;}
        }
    }return used;
}
