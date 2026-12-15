// Empirical distribution of shortest path shapes learned on independent training mazes.
// At inference a path template is compatible only if every required observed cell is passable.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <map>
#include <random>
#include <vector>
namespace {
using namespace std;
constexpr int dx[]={0,1,0,-1,1,1,-1,-1},dy[]={-1,0,1,0,-1,1,1,-1};
constexpr int D=43, capacity=768, inf=16000;
struct Path {
    uint64_t bits[2]{};
    void put(int i,int a){bits[i/21]|=uint64_t(a)<<(3*(i%21));}
    int get(int i)const{return (bits[i/21]>>(3*(i%21)))&7;}
    bool operator<(const Path& b)const{return bits[0]!=b.bits[0]?bits[0]<b.bits[0]:bits[1]<b.bits[1];}
};
struct Group {int seen=0;vector<Path> paths;};
map<int,Group> bank;
mt19937 rng(1203479);
int actions[8][8], inverse[8][8];
void init(){
    for(int t=0;t<8;++t)for(int a=0;a<8;++a){
        int x=dx[a],y=dy[a];
        if(t&1)swap(x,y);
        if(t&2)x=-x;
        if(t&4)y=-y;
        for(int b=0;b<8;++b)if(dx[b]==x&&dy[b]==y){actions[t][a]=b;inverse[t][b]=a;}
    }
}
struct Orientation {int key,t;};
Orientation align(int x,int y,int vs,int hs,int steps){
    int t=0;
    if(abs(vs)<abs(hs)){swap(vs,hs);swap(x,y);t=1;}
    if(vs<0)t|=2;
    if(hs<0)t|=4;
    int key=(((steps*D+abs(vs))*D+abs(hs))*2+(x&1))*2+(y&1);
    return {key,t};
}
struct Board{
    int w,h;
    const char* m;
    vector<array<int,8>> known;
    Board(const char* grid,int width,int height):w(width),h(height),m(grid),known(w*h){
        for(int u=0;u<w*h;++u){
            known[u].fill(-1);
            if(!road(u))continue;
            for(int a=0;a<8;++a){
                int v=u+dx[a]+dy[a]*w;
                if(road(v)&&road(u+dx[a])&&road(u+dy[a]*w))known[u][a]=v;
            }
        }
    }
    bool inside(int p)const{return p>=0&&p<w*h&&p%w>0&&p%w<w-1&&p/w>0&&p/w<h-1;}
    bool road(int p)const{return inside(p)&&m[p]!='#'&&m[p]!='?';}
    vector<int> dist(int p, vector<int>* first=nullptr)const{
        vector<int>d(w*h,inf),q{p};d[p]=0;
        if(first)first->assign(w*h,0);
        for(size_t i=0;i<q.size();++i){
            int u=q[i];
            for(int a=0;a<8;++a){
                int v=known[u][a];if(v<0||d[v]<d[u]+1)continue;
                if(d[v]==inf){q.push_back(v);d[v]=d[u]+1;}
                if(first)(*first)[v]|=(u==p?1<<a:(*first)[u]);
            }
        }
        return d;
    }
};
}
extern "C" __declspec(dllexport) void add_paths(const char* m,int w,int h){
    using namespace std;
    init();Board b(m,w,h);
    vector<int> origins;
    for(int u=0;u<w*h;++u)if(b.road(u))origins.push_back(u);
    shuffle(origins.begin(),origins.end(),rng);
    for(int p:origins){
        vector<int>d(w*h,-1),parent(w*h),last(w*h),q{p};d[p]=0;
        int order=rng()%8;
        for(size_t i=0;i<q.size();++i){
            int u=q[i];
            if(d[u]>=42)continue;
            for(int k=0;k<8;++k){
                int a=inverse[order][k],v=b.known[u][a];
                if(v<0||d[v]>=0)continue;
                parent[v]=u;last[v]=a;d[v]=d[u]+1;q.push_back(v);
                auto orientation=align(p%w,p/w,v%w-p%w,v/w-p/w,d[v]);
                auto& group=bank[orientation.key];++group.seen;
                int index=group.seen<=capacity?group.seen-1:rng()%group.seen;
                if(index>=capacity)continue;
                Path path;
                for(int z=v,j=d[v]-1;j>=0;z=parent[z],--j)path.put(j,actions[orientation.t][last[z]]);
                if(index==int(group.paths.size()))group.paths.push_back(path);
                else group.paths[index]=path;
            }
        }
    }
}
extern "C" __declspec(dllexport) int save_paths(const char* file){
    using namespace std;
    ofstream s(file,ios::binary);
    for(auto& item:bank){
        int key=item.first;
        auto& g=item.second;int size=int(g.paths.size());
        for(int v:{key,g.seen,size})s.write(reinterpret_cast<const char*>(&v),sizeof(v));
        s.write(reinterpret_cast<const char*>(g.paths.data()),sizeof(Path)*size);
    }
    return int(bank.size());
}
extern "C" __declspec(dllexport) int read_paths(const char* file){
    using namespace std;
    init();bank.clear();ifstream s(file,ios::binary);int key;
    while(s.read(reinterpret_cast<char*>(&key),sizeof(key))){
        auto& g=bank[key];int size=0;
        s.read(reinterpret_cast<char*>(&g.seen),sizeof(int));s.read(reinterpret_cast<char*>(&size),sizeof(int));
        if(size<1||size>capacity)return -1;
        g.paths.resize(size);if(!s.read(reinterpret_cast<char*>(g.paths.data()),size*sizeof(Path)))return -1;
    }
    return int(bank.size());
}
extern "C" __declspec(dllexport) void path_votes(const char* m,int w,int h,int pos,int previous,
    const int* sites,const int* now,const int* old,double* out){
    using namespace std;
    fill(out,out+8*2*8,0.);
    Board b(m,w,h);
    vector<int> first;
    auto d=b.dist(pos,&first),before=b.dist(previous);
    array<vector<int>,2> other,previous_site;
    for(int s=0;s<2;++s){
        other[s]=b.dist(sites[2*s]);auto second=b.dist(sites[2*s+1]);
        for(int u=0;u<w*h;++u)other[s][u]=min(other[s][u],second[u]);
    }
    for(int s=0;s<2;++s){
        int dist=now[s];
        if(dist<=0)continue;
        for(int u=0;u<w*h;++u){
            int prefix=d[u],rem=dist-prefix;
            if(rem<=0||rem>=D||(old[s]>=0&&before[u]+rem<old[s]))continue;
            // Any unobserved next edge must need an unknown destination or side cell.
            bool border=false;
            for(int dir=0;dir<8;++dir){
                int z=u+w*dy[dir]+dx[dir];
                if(b.inside(z)&&m[z]!='#'&&b.known[u][dir]<0){border=true;break;}
            }
            if(u!=pos&&!border)continue;
            for(int site=0;site<2;++site){
                int end=sites[s*2+site],xe=end%w-u%w,ye=end/w-u/w;
                if(max(abs(xe),abs(ye))>rem)continue;
                auto orientation=align(u%w,u/w,xe,ye,rem);
                auto found=bank.find(orientation.key);if(found==bank.end())continue;
                const auto& g=found->second;
                array<int,8> matches{}, joint{};
                for(auto& path:g.paths){
                    int p=u,first_dir=-1;
                    bool ok=true,both=true;
                    for(int j=0;j<rem;++j){
                        int a=inverse[orientation.t][path.get(j)],v=p+dx[a]+dy[a]*w;
                        if(!j){first_dir=a;if(u!=pos&&b.known[u][a]>=0){ok=false;break;}}
                        if(!b.inside(v)||m[v]=='#'||m[p+dx[a]]=='#'||m[p+dy[a]*w]=='#'||
                            d[v]<prefix+j+1||other[s][v]<rem-j-1||
                            (old[s]>=0&&before[v]+rem-j-1<old[s])){ok=false;break;}
                        if(both&&(prefix+j+1+other[1-s][v]<now[1-s]||
                            (old[1-s]>=0 && before[u]+j+1+other[1-s][v]<old[1-s])))both=false;
                        p=v;
                    }
                    if(!ok)continue;
                    ++matches[first_dir];if(both)++joint[first_dir];
                }
                for(int k=0;k<8;++k)if(matches[k]){
                    int mask=u==pos?1<<k:first[u];
                    for(int a=0;a<8;++a)if(mask&(1<<a)){
                        double* f=out+(a*2+s)*8;
                        double probability=double(matches[k])/g.paths.size();
                        double mass=probability*g.seen,paired=double(joint[k])/g.paths.size()*g.seen;
                        if(u==pos){f[0]+=mass;f[1]+=paired;f[2]+=probability;}
                        else{f[3]+=mass;f[4]+=paired;f[5]+=probability;f[6]=max(f[6],double(prefix)/dist);}
                        f[7]=max(f[7],probability);
                    }
                }
            }
        }
    }
}
