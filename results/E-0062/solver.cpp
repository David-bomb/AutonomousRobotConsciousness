// Bounded binary search over every unknown cell. In each node all completions contain the undergraph
// and are contained in the overgraph, including both support cells of a diagonal.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <deque>
#include <string>
#include <unordered_map>
#include <vector>
namespace {
constexpr int INF=100000000;
constexpr int DX[8]={0,1,0,-1,1,1,-1,-1},DY[8]={-1,0,1,0,-1,1,1,-1};
using Board=std::vector<uint8_t>;
struct Arc { int dest=-1,side1=-1,side2=-1; };
struct Walk{
    std::array<int,4> distance{INF,INF,INF,INF};
    std::array<int,4> near{-1,-1,-1,-1};
    std::array<uint8_t,4> first{};
    std::vector<int> parent;
};
struct Entry{Board board;Walk current,neighbor;};
enum Answer{NO=0,YES=1,UNKNOWN=2};
struct Solver{
    int w,h,n,start,goal,target,extra,other,per_anchor,cap;
    std::array<int,3> wanted;
    const uint8_t* kinds;
    const uint8_t* seeds;
    bool write_boards;
    std::vector<std::array<Arc,8>> edges;
    std::deque<Entry> pool;
    std::unordered_map<std::string,int> ids;
    int nodes=0,prunes=0,cuts=0,cubes=0,walks=0,first_witness=-1,rootF=-1,rootR=-1;
    Solver(int w_,int h_,int pos,int b,int t,int f,int r,int k,int from,int d,int budget,int capacity,
           const uint8_t* types,const uint8_t* proposals,bool boards):
        w(w_),h(h_),n(w*h),start(pos),goal(b),target(t),extra(k),other(from),per_anchor(budget),cap(capacity),
        wanted{f<0?INF:f,r<0?INF:r,d<0?INF:d},kinds(types),seeds(proposals),write_boards(boards),edges(n){
        for(int p=0;p<n;p++)for(int a=0;a<8;a++){
            int x=p%w,y=p/w,nx=x+DX[a],ny=y+DY[a];
            if(nx>=0&&nx<w&&ny>=0&&ny<h)edges[p][a]={ny*w+nx,y*w+nx,ny*w+x};
        }
    }
    Walk scan(const Board& g,int src){
        walks++;Walk s;s.parent.assign(n,-1);
        if(src<0 || !g[src])return s;
        std::vector<int> ds(n,-1),queue(n);
        std::vector<uint8_t> bits(n);
        int tail=1;queue[0]=src;ds[src]=0;
        for(int i=0;i<tail;i++){
            int p=queue[i];
            auto observe=[&](int k){
                if(ds[p]<s.distance[k]){s.distance[k]=ds[p];s.near[k]=p;s.first[k]=0;}
                if(ds[p]==s.distance[k])s.first[k]|=bits[p];
            };
            if(p==goal)observe(0);
            if(kinds[p])observe(kinds[p]);
            if(p==target)observe(3);
            for(int a=0;a<8;a++){
                auto arc=edges[p][a];int q=arc.dest;
                if(q<0 || !g[q] || !g[arc.side1] || !g[arc.side2])continue;
                if(ds[q]==-1){ds[q]=ds[p]+1;s.parent[q]=p;queue[tail++]=q;}
                if(ds[q]==ds[p]+1)bits[q]|=(p==src ? 1<<a : bits[p]);
            }
        }
        return s;
    }
    int length(const Entry& e,int constraint)const{
        return constraint<2 ? e.current.distance[constraint+1] : e.neighbor.distance[extra];
    }
    bool matches(const Entry& e)const{
        for(int j=0;j<(extra<0?2:3);j++)if(length(e,j)!=wanted[j])return false;
        return true;
    }
    int remember(const Board& g){
        std::string key(reinterpret_cast<const char*>(g.data()),n);
        auto existing=ids.find(key);if(existing!=ids.end())return existing->second;
        int i=int(pool.size());ids.emplace(std::move(key),i);
        pool.emplace_back();Entry& e=pool.back();e.board=g;e.current=scan(g,start);
        if(extra>=0)e.neighbor=scan(g,other);
        if(first_witness<0 && matches(e))first_witness=i;
        return i;
    }
    std::vector<int> supports(const Entry& e,int j)const{
        const Walk& walk=j<2?e.current:e.neighbor;
        int p=walk.near[j<2?j+1:extra];std::vector<int> v;
        while(p>=0 && walk.parent[p]>=0){
            int q=walk.parent[p];v.push_back(p);
            if(q%w!=p%w && q/w!=p/w){v.push_back(q/w*w+p%w);v.push_back(p/w*w+q%w);}
            p=q;
        }
        return v;
    }
    Answer search(Board& fixed,int anchor,int depth,int& used){
        if(used>=per_anchor){cuts++;return UNKNOWN;}
        used++;nodes++;
        Board under(n),over(n),proposal(n);
        for(int i=0;i<n;i++){
            under[i]=fixed[i]==1;over[i]=fixed[i]!=2;
            proposal[i]=fixed[i]?under[i]:seeds[anchor*n+i];
        }
        const Entry& lo=pool[remember(under)];
        const Entry& hi=pool[remember(over)];
        if(depth==0){rootF=hi.current.distance[1];rootR=hi.current.distance[2];}
        int m=extra<0?2:3;
        for(int j=0;j<m;j++)if(length(hi,j)>wanted[j] || length(lo,j)<wanted[j]){
            prunes++;return NO;
        }
        const Entry& candidate=pool[remember(proposal)];
        if(matches(lo)&&matches(hi)){cubes++;return YES;}
        if(matches(candidate))return YES;
        Board repaired=proposal;
        for(int j=0;j<m;j++)if(length(candidate,j)>wanted[j]){
            for(int p:supports(hi,j))repaired[p]=1;
        }
        const Entry& bridge=pool[remember(repaired)];
        if(matches(bridge))return YES;
        int split=-1;uint8_t preferred=1;
        for(int order=0;order<m && split<0;order++){
            int j=(anchor+depth+order)%m;int d=length(candidate,j);
            if(d==wanted[j])continue;
            bool close=d<wanted[j];auto path=supports(close?candidate:hi,j);
            std::vector<int> vars;
            for(int p:path)if(!fixed[p] && (close || !proposal[p]))vars.push_back(p);
            if(!vars.empty()){
                split=vars[(vars.size()/2+anchor)%vars.size()];preferred=close?2:1;
            }
        }
        if(split<0){
            for(int i=0;i<n;i++)if(!fixed[i]){split=i;preferred=proposal[i]?1:2;break;}
        }
        if(split<0)return matches(candidate)?YES:NO;
        // A proper branch partition. The two children cover every extension of the current assignment.
        fixed[split]=preferred;Answer left=search(fixed,anchor,depth+1,used);
        if(left==YES){fixed[split]=0;return YES;}
        fixed[split]=3-preferred;Answer right=search(fixed,anchor,depth+1,used);fixed[split]=0;
        if(right==YES || matches(lo) || matches(hi))return YES;
        return left==UNKNOWN || right==UNKNOWN ? UNKNOWN:NO;
    }
};
}
extern "C" __declspec(dllexport) int solve56(const uint8_t* hard,const uint8_t* kinds,const uint8_t* proposals,
    int w,int h,int pos,int goal,int target,int f,int r,int extra,int other,int d,int anchors,int budget,int cap,
    int32_t* distances,uint8_t* bits,int32_t* rawids,uint8_t* boards,int32_t* stats){
    Solver s(w,h,pos,goal,target,f,r,extra,other,d,budget,cap,kinds,proposals,boards!=nullptr);
    Board fixed(hard,hard+w*h),proposal(w*h);
    for(int k=0;k<8;k++){
        for(int i=0;i<w*h;i++)proposal[i]=fixed[i]?fixed[i]==1:bool(proposals[k*w*h+i]);
        rawids[k]=s.remember(proposal);
    }
    bool excluded=false;
    for(int k=0;k<anchors;k++){
        int used=0;Answer a=s.search(fixed,2*k,0,used);
        if(a==NO){excluded=true;break;}
    }
    int count=int(s.pool.size());
    if(count>cap)return -count;
    for(int i=0;i<count;i++){
        const Entry& e=s.pool[i];
        for(int g=0;g<4;g++){
            distances[5*i+g]=e.current.distance[g]==INF?-1:e.current.distance[g];bits[4*i+g]=e.current.first[g];
        }
        distances[5*i+4]=extra<0 || e.neighbor.distance[extra]==INF?-1:e.neighbor.distance[extra];
        if(boards)std::memcpy(boards+i*w*h,e.board.data(),w*h);
    }
    stats[0]=count;stats[1]=s.nodes;stats[2]=s.prunes;stats[3]=s.first_witness>=0?YES:(excluded?NO:UNKNOWN);
    stats[4]=s.cuts;stats[5]=s.cubes;stats[6]=s.walks;stats[7]=s.rootF==INF?-1:s.rootF;
    stats[8]=s.rootR==INF?-1:s.rootR;stats[9]=s.first_witness;
    return count;
}
