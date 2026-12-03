// Train-only collection of noisy physical walk prefixes and exact service-distance gradients.
// The prediction encoder below can also be called independently on an ordinary Observation.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>
namespace {
using namespace std;
constexpr int side=25, radius=side/2, scalar=26, dims=side*side+scalar, record=dims+8;
constexpr int dx[]={0,1,0,-1,1,1,-1,-1},dy[]={-1,0,1,0,-1,1,1,-1};
int encode(const char* map,int w,int h,int p,const int* sites,const int* now,const int* prev,
    int old_dx,int old_dy,int fuel,int health,int target,uint8_t* input,int* perm){
    int px=p%w,py=p/w;
    int a=sites[target*2],b=sites[target*2+1];
    auto taxi=[&](int z){return abs(z%w-px)+abs(z/w-py);};
    if(taxi(b)<taxi(a))swap(a,b);
    int xx=a%w-px,yy=a/w-py;
    bool sw=abs(xx)<abs(yy);
    int sx=(sw?yy:xx)<0?-1:1,sy=(sw?xx:yy)<0?-1:1;
    auto tx=[&](int x,int y){return (sw?y:x)*sx;};
    auto ty=[&](int x,int y){return (sw?x:y)*sy;};
    for(int i=0;i<8;++i)
        for(int j=0;j<8;++j)if(tx(dx[i],dy[i])==dx[j] && ty(dx[i],dy[i])==dy[j])perm[i]=j;
    for(int vy=-radius;vy<=radius;++vy)for(int vx=-radius;vx<=radius;++vx){
        int x=px+vx,y=py+vy,u=y*w+x;
        bool outside=x<0||x>=w||y<0||y>=h;
        char c=outside?'#':map[u];
        int code=outside?3:c=='?'?0:c=='#'?1:2;
        if(!outside){
            if(u==sites[4])code=6;
            else if(u==a||u==b)code=4;
            else if(u==sites[(1-target)*2]||u==sites[(1-target)*2+1])code=5;
            else if(c=='A')code=7;
        }
        input[(ty(vx,vy)+radius)*side+tx(vx,vy)+radius]=uint8_t(code);
    }
    uint8_t* v=input+side*side;int n=0;
    auto put=[&](int value){v[n++]=uint8_t(clamp(value+100,0,255));};
    int c=sites[(1-target)*2],e=sites[(1-target)*2+1];if(taxi(e)<taxi(c))swap(c,e);
    for(int s:{a,b,c,e,sites[4]}){put(tx(s%w-px,s/w-py));put(ty(s%w-px,s/w-py));}
    put(now[target]);put(now[1-target]);
    put(prev[target]<0?3:prev[target]-now[target]);put(prev[1-target]<0?3:prev[1-target]-now[1-target]);
    put(tx(old_dx,old_dy));put(ty(old_dx,old_dy));
    put(sw?py%2:px%2);put(sw?px%2:py%2);
    put((sw?(sx<0?h-1-py:py):(sx<0?w-1-px:px)));
    put((sw?(sy<0?w-1-px:px):(sy<0?h-1-py:py)));
    put(sw?h:w);put(sw?w:h);
    put(fuel);put(health);put(target);put(taxi(a));
    return n;
}
}
extern "C" __declspec(dllexport) void spatial_input(const char* map,int w,int h,int p,const int* sites,
    const int* now,const int* prev,int dx0,int dy0,int fuel,int health,int target,uint8_t* input,int* perm){
    encode(map,w,h,p,sites,now,prev,dx0,dy0,fuel,health,target,input,perm);
}
extern "C" __declspec(dllexport) int sample_walks(const char* grid,int w,int h,int fuel,int health,
    uint32_t seed,int maxrows,uint8_t* output){
    using namespace std;
    vector<array<int,8>> adj(w*h);int sites[5],nf=0,nr=0,start=0;
    for(int p=0;p<w*h;++p){
        char c=grid[p];adj[p].fill(-1);if(c=='#')continue;
        if(c=='A')start=p;
        if(c=='F')sites[nf++]=p;
        if(c=='R')sites[2+nr++]=p;
        if(c=='B')sites[4]=p;
        for(int a=0;a<8;++a){
            int q=p+dx[a]+dy[a]*w;
            if(grid[q]!='#'&&grid[p+dx[a]]!='#'&&grid[p+dy[a]*w]!='#')adj[p][a]=q;
        }
    }
    if(nf!=2||nr!=2)return -1;
    array<vector<int>,2> d;
    for(int s=0;s<2;++s){
        d[s].assign(w*h,9999);
        vector<int> queue{sites[2*s],sites[2*s+1]};
        for(int p:queue)d[s][p]=0;
        for(size_t i=0;i<queue.size();++i){int u=queue[i];
            for(int v:adj[u])if(v>=0&&d[s][v]==9999){d[s][v]=d[s][u]+1;queue.push_back(v);}
        }
    }
    mt19937 rng(seed);int count=0;
    for(int trip=0;trip<4&&count<maxrows;++trip){
        int p=start,prev[2]{-1,-1},last=8,f=fuel,hp=health;
        vector<char> memory(w*h,'?');
        for(int j=0;j<4;++j)memory[sites[j]]=j<2?'F':'R';
        bool touched_f=false,touched_r=false;
        int cap=min(maxrows,count+maxrows/4);
        for(int t=0;t<95&&f>0&&hp>0&&p!=sites[4]&&count<cap&&!(touched_f&&touched_r);++t){
            for(int iy=-1;iy<=1;++iy)for(int ix=-1;ix<=1;++ix)memory[p+iy*w+ix]=grid[p+iy*w+ix];
            int now[2]={d[0][p],d[1][p]};
            int nlegal=0;for(int v:adj[p])nlegal+=v>=0;
            if(nlegal>1 && rng()%100<(nlegal>2?97u:38u)){
                for(int s=0;s<2&&count<maxrows;++s){
                    if(!now[s]||now[s]>80)continue;
                    auto out=output+count*record;int perm[8];
                    encode(memory.data(),w,h,p,sites,now,prev,last==8?0:dx[last],
                        last==8?0:dy[last],f,hp,s,out,perm);
                    for(int a=0;a<8;++a){int v=adj[p][a];
                        out[dims+perm[a]]=v<0?3:uint8_t(d[s][v]-now[s]+1);}
                    ++count;
                }
            }
            int target=2*hp-now[1]<f-now[0]?1:0;
            if(trip==1)target=(f<75)?0:1;
            if(trip==2)target=(hp<70)?1:0;
            if(trip==3)target=(t/11)%2;
            if(now[target]==0)target=1-target;
            int chosen=-1;double highest=-1.e10;
            bool probe=rng()%100 < (trip==3?40u:14u);
            for(int a=0;a<8;++a){int v=adj[p][a];if(v<0)continue;
                double grade=(probe?0.:2.*(now[target]-d[target][v]))+(rng()%1000)/1000.;
                if(probe&&last<8&&dx[a]==-dx[last]&&dy[a]==-dy[last])grade-=.8;
                if(grade>highest){highest=grade;chosen=a;}
            }
            if(chosen<0)break;
            prev[0]=now[0];prev[1]=now[1];last=chosen;p=adj[p][chosen];
            --f;if(t%2)--hp;
            if(grid[p]=='R'){hp=100;touched_r=true;}
            if(grid[p]=='F'){f=100;touched_f=true;}
        }
    }
    return count;
}
