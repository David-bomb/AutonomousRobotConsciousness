// Counts induced shortest-path candidates consistent with both physical readings.
// Conditional on observed tiles plus a proposed path, a chord would shorten it.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
using namespace std;
namespace {
constexpr int INF=10000;
constexpr int dx[]={0,1,0,-1,1,1,-1,-1},dy[]={-1,0,1,0,-1,1,1,-1};
using Graph=vector<array<int,8>>;
vector<int> wave(const Graph& g,int p,int q=-1){
    vector<int> dist(g.size(),INF),queue(g.size());int end=0;dist[p]=0;queue[end++]=p;
    if(q>=0&&q!=p){dist[q]=0;queue[end++]=q;}
    for(int j=0;j<end;j++){int u=queue[j];for(int v:g[u])if(v>=0&&dist[v]==INF){dist[v]=dist[u]+1;queue[end++]=v;}}
    return dist;
}
struct Search {
    const char* grid;int w,h,d,old_d,other_d,old_other,target,cap;
    const Graph &g;const vector<int> &lower,&from,&previous,&upper,&other;
    vector<int> path_index,opened;
    int found=0,nodes=0,deepest=0,least_hidden=INF;double weight=0;
    bool open(int u)const{return grid[u]!='?'||opened[u]>0;}
    void trace(int u,int depth,int distance_old,int hidden,double mass){
        if(nodes>=cap)return;nodes++;
        if(lower[u]>d-depth||from[u]<depth||upper[u]<d-depth||distance_old+d-depth<old_d||depth+other[u]<other_d||distance_old+other[u]<old_other)return;
        deepest=max(deepest,depth);
        if(u==target){if(depth==d){found++;weight+=mass;least_hidden=min(least_hidden,hidden);}return;}
        if(depth==d || (upper[u]==0&&u!=target))return;
        int valid[8],count=0;
        for(int a=0;a<8;a++){
            int v=g[u][a];if(v<0||path_index[v]>=0||lower[v]>d-depth-1)continue;
            // Opening a diagonal forces the two orthogonal corner cells open.
            int c1=u/w*w+v%w,c2=v/w*w+u%w;opened[c1]++;opened[c2]++;
            bool chord=false;
            for(int b=0;b<8;b++){
                int z=g[v][b];if(z<0||z==u||path_index[z]<0)continue;
                if(!dx[b]||!dy[b]||(open(v/w*w+z%w)&&open(z/w*w+v%w))){chord=true;break;}
            }
            opened[c1]--;opened[c2]--;if(!chord)valid[count++]=a;
        }
        // Rotate the enumerated directions by location to reduce orientation bias.
        int offset=count ? (u*17+target*13+depth)%count:0;
        for(int i=0;i<count && nodes<cap;i++){
            int v=g[u][valid[(i+offset)%count]];int c1=u/w*w+v%w,c2=v/w*w+u%w;
            path_index[v]=depth+1;opened[v]++;opened[c1]++;opened[c2]++;
            trace(v,depth+1,min(previous[v],distance_old+1),hidden+(grid[v]=='?'),mass/count);
            path_index[v]=-1;opened[v]--;opened[c1]--;opened[c2]--;
        }
    }
};
}
extern "C" __declspec(dllexport) void induced(const char* mem,int w,int h,int pos,int old,const int* sites,const int* curr,const int* prior,int budget,float* output){
    int n=w*h;Graph graphs[3]={Graph(n),Graph(n),Graph(n)};fill(output,output+8*2*2*2*6,0.f);
    for(int mode=0;mode<3;mode++){
        auto acceptable=[&](int x,int y){if(x<0||y<0||x>=w||y>=h)return false;char c=mem[y*w+x];return c!='?'?c!='#':mode && (mode==1 || (x>0&&y>0&&x+1<w&&y+1<h&&(x%2||y%2)));};
        auto &g=graphs[mode];for(int y=0;y<h;y++)for(int x=0;x<w;x++){int u=y*w+x;g[u].fill(-1);if(!acceptable(x,y))continue;for(int a=0;a<8;a++){int X=x+dx[a],Y=y+dy[a];if(acceptable(X,Y)&&acceptable(x,Y)&&acceptable(X,y))g[u][a]=Y*w+X;}}
    }
    const auto& known=graphs[0];auto from=wave(known,pos),previous=wave(known,old);array<vector<int>,2> upper={wave(known,sites[1],sites[2]),wave(known,sites[3],sites[4])};
    for(int k=0;k<2;k++){
        int d=curr[k];if(d<=0||d>65)continue;
        for(int mode=0;mode<2;mode++)for(int station=0;station<2;station++){
            const auto& g=graphs[mode+1];int target=sites[1+2*k+station];auto lower=wave(g,target);
            for(int a=0;a<8;a++)if(known[pos][a]>=0){
                int v=known[pos][a];Search task{mem,w,h,d,prior[k],curr[1-k],prior[1-k],target,budget,g,lower,from,previous,upper[k],upper[1-k],vector<int>(n,-1),vector<int>(n)};
                task.path_index[pos]=0;task.path_index[v]=1;task.opened[pos]=task.opened[v]=1;
                task.trace(v,1,min(previous[v],previous[pos]+1),0,1.);
                float* row=output+((((a*2+k)*2+mode)*2+station)*6);
                row[0]=task.found>0; row[1]=task.nodes>=budget;row[2]=(float)(log1p(task.found)/8.);row[3]=(float)(log1p(1e8*task.weight)/16.);row[4]=(float)task.deepest/d;row[5]=task.found?(float)task.least_hidden/d:1.f;
            }
        }
    }
}
