// Fields on one observed snapshot. All storage is local to this call.
#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <vector>

namespace {
constexpr int inf = 1000000000;
const int dx[] = {0, 1, 0, -1, 1, 1, -1, -1};
const int dy[] = {-1, 0, 1, 0, -1, 1, 1, -1};
using Vec = std::vector<int>;

struct Grid {
    int w, h, stride, n;
    std::vector<char> cell;
    Vec delta, center, unknown;
    std::vector<std::array<unsigned char, 8>> edge;
    std::array<Vec, 2> sites;
    Grid(const char* memory, int width, int height)
        : w(width), h(height), stride(w+2), n((h+2)*stride), cell(n,'#'),
          delta(8), center(n), unknown(n), edge(n) {
        for (int a=0; a<8; ++a) delta[a]=dx[a]+dy[a]*stride;
        for (int y=0; y<h; ++y) for (int x=0; x<w; ++x) {
            int p=id(x,y);
            char c=cell[p]=memory[y*w+x];
            if (c=='F' || c=='R') sites[c=='R'].push_back(p);
        }
        for (int y=0; y<h; ++y) for (int x=0; x<w; ++x) {
            int p=id(x,y);
            if (cell[p]=='#') continue;
            unknown[p]=(cell[p]=='?');
            for (int a=0; a<8; ++a) {
                char dest=cell[p+delta[a]], side1=cell[p+dx[a]], side2=cell[p+dy[a]*stride];
                unknown[p]+=(dest=='?');
                if (dest=='#' || side1=='#' || side2=='#') continue;
                bool speculative=(cell[p]=='?' || dest=='?' || side1=='?' || side2=='?');
                edge[p][a]=speculative ? 3 : 1;
            }
            center[p]=(unknown[p]==0);
        }
    }
    int id(int x,int y) const { return (y+1)*stride+x+1; }

    // Dial's algorithm with integral lengths {1,3}. mode 1 only uses known edges,
    // mode 2 counts all possible edges as one step for an optimistic lower bound.
    Vec distances(const Vec& sources, int mode) const {
        Vec d(n,inf);
        std::array<std::deque<int>,4> buckets;
        for(int p:sources) { d[p]=0; buckets[0].push_back(p); }
        size_t active=sources.size();
        for(int length=0;active;++length) {
            auto& q=buckets[length%4];
            while(!q.empty()) {
                int p=q.front(); q.pop_front(); --active;
                if(d[p]!=length) continue;
                for(int a=0;a<8;++a) {
                    int weight=edge[p][a];
                    if(!weight || (mode==1 && weight>1)) continue;
                    int dest=p+delta[a], next=length+(mode==2?1:weight);
                    if(next>=d[dest]) continue;
                    d[dest]=next; buckets[next%4].push_back(dest); ++active;
                }
            }
        }
        return d;
    }

    bool required_visit(int p,int prev,char kind) const {
        if(cell[p]==kind || cell[prev]==kind) return true;
        Vec queue{p};
        std::vector<unsigned char> reach(n), cover(n);
        reach[p]=1;
        for(size_t i=0;i<queue.size();++i) {
            int node=queue[i];
            cover[node]=1;
            for(int a=0;a<8;++a) {
                int next=node+delta[a];
                cover[next]=1;
                if(!edge[node][a] || !center[next] || cell[next]==kind || reach[next]) continue;
                reach[next]=1; queue.push_back(next);
            }
        }
        for(int y=0;y<h;++y) for(int x=0;x<w;++x) {
            int node=id(x,y);
            char c=cell[node];
            if(c!='?' && c!='F' && c!='R' && !cover[node]) return true;
        }
        return false;
    }
};
}

extern "C" __declspec(dllexport) void spatial_fields(
    const char* memory,int w,int h,int x,int y,int gx,int gy,int f,int r,
    int previous,int moved,int use_proof,float* target,float* move,unsigned char* mask) {
    Grid g(memory,w,h);
    int p=g.id(x,y), goal=g.id(gx,gy);
    int prev=(previous>=0 && moved==1)?p-g.delta[previous]:p;
    Vec goal_field=g.distances({goal},0), from_p;
    int sensor[]={0,f,r};
    for(int a=0;a<8;++a) mask[a]=g.edge[p][a]!=0;
    for(int k=0;k<3;++k) {
        float* t=target+k*10;
        t[k]=1;
        if(k && (sensor[k]<0 || g.sites[k-1].empty())) continue;
        Vec estimated, known, lower;
        const Vec* field=&goal_field;
        int d=goal_field[p], nearest_goal=0;
        if(k) {
            const auto& sites=g.sites[k-1];
            estimated=g.distances(sites,0);
            known=g.distances(sites,1);
            lower=g.distances(sites,2);
            d=sensor[k];
            bool exact=(known[p]==d);
            field=exact?&known:&estimated;
            t[6]=exact;
            char kind=k==1?'F':'R';
            t[7]=g.cell[p]==kind || g.cell[prev]==kind || (use_proof && g.required_visit(p,prev,kind));
            t[8]=std::any_of(sites.begin(),sites.end(),[&](int site){return g.center[site]!=0;});
            // Among equally short estimated paths to a service, use its remaining distance
            // to B as an input. An inaccessible station cannot influence this estimate.
            nearest_goal=inf;
            if(estimated[p]<inf) {
                if(from_p.empty()) from_p=g.distances({p},0);
                for(int site:sites) if(from_p[site]==estimated[p])
                    nearest_goal=std::min(nearest_goal,goal_field[site]);
            }
        }
        t[3]=1;
        t[4]=std::clamp(std::log2((std::min(goal_field[p],10000)+1.f)/(d+1.f)),-6.f,6.f);
        t[5]=std::log2(1.f+std::min(d,10000))/6.f;
        t[9]=k ? std::clamp((d+double(nearest_goal)-goal_field[p])/(goal_field[p]+1.),0.,3.) : 0.;
        int best=inf;
        for(int a=0;a<8;++a) if(mask[a]) best=std::min(best,(*field)[p+g.delta[a]]);
        for(int a=0;a<8;++a) {
            if(!mask[a]) continue;
            int dest=p+g.delta[a];
            float* m=move+(a*3+k)*5;
            m[0]=float(std::min(6,(*field)[dest]-best));
            m[1]=k && lower[dest]>=d;
            m[2]=(dest==prev && moved==1);
            m[3]=g.unknown[dest]/5.f;
            m[4]=(k && g.cell[dest]==(k==1?'F':'R'));
        }
    }
}
