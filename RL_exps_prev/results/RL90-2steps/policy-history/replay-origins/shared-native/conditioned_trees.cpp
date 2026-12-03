// Draw hypothetical trees from public terrain, then exchange only unrevealed corridor edges.
// A vote is counted only after all available service readings agree exactly.
#include "posterior.cpp"
#include <unordered_set>

namespace {
struct GaugeTree {
    int w,h,pos,prev,goal,fd,rd,pf,pr;
    array<int,4> shift;
    array<int,5> marker;
    vector<char> partial;
    vector<int> doors,local;
    int prevdir=-1;

    bool compatible() {
        if(w%2==0 || h%2==0)return false;
        for(int p=0;p<w*h;++p) {
            int x=p%w,y=p/w;
            bool open=partial[p]!='#' && partial[p]!='?';
            if(!x||!y||x==w-1||y==h-1) {if(open)return false;continue;}
            if(!(x%2)&&!(y%2)&&open)return false;
            if(x%2 && y%2 && partial[p]=='#')return false;
            if(((x+y)%2) && partial[p]=='?') {
                doors.push_back(p);
                if(abs(x-pos%w)+abs(y-pos/w)<=14)local.push_back(p);
            }
        }
        for(int j=0;j<4;++j)if(pos+shift[j]==prev)prevdir=j;
        return prev==pos||prevdir>=0;
    }

    struct Paths {
        vector<int> depth,parent,first;
        int error=0;
    };

    int next(const Paths& paths,int site,int direction) const {
        int value=paths.depth[site];
        if(direction>=0)value+=paths.first[site]==direction?-1:1;
        return value;
    }
    int gauge(const Paths& paths,int kind,int a) const {
        return min(next(paths,marker[2*kind],a),next(paths,marker[2*kind+1],a));
    }
    Paths inspect(const vector<char>& grid) const {
        int n=w*h;
        Paths s{vector<int>(n,-1),vector<int>(n,-1),vector<int>(n,-1)};
        vector<int> queue{pos};s.depth[pos]=0;
        for(size_t j=0;j<queue.size();++j) {
            int p=queue[j];
            for(int a=0;a<4;++a) {
                int q=p+shift[a];
                if(grid[q]=='#'||s.depth[q]>=0)continue;
                s.depth[q]=s.depth[p]+1;s.parent[q]=p;s.first[q]=p==pos?a:s.first[p];
                queue.push_back(q);
            }
        }
        s.error=abs(gauge(s,0,-1)-fd)+abs(gauge(s,1,-1)-rd);
        if(pf>=0)s.error+=abs(gauge(s,0,prevdir)-pf);
        if(pr>=0)s.error+=abs(gauge(s,1,prevdir)-pr);
        return s;
    }

    bool draw(mt19937& rng,int style,vector<char>& grid) const {
        if(!completion(partial,w,h,goal,rng,style%2,grid))return false;
        int edges=0;
        for(int y=1;y<h-1;++y)for(int x=1;x<w-1;++x)
            if((x+y)%2 && grid[y*w+x]!='#')++edges;
        return edges==(w/2)*(h/2)-1;
    }

    bool propose(const vector<char>& grid,const Paths& from,mt19937& rng,int& open,int& close) const {
        if(doors.empty())return false;
        for(int attempt=0;attempt<20;++attempt) {
            const auto& pool=attempt%3!=0 && !local.empty()?local:doors;
            open=pool[rng()%pool.size()];
            if(grid[open]!='#')continue;
            int offset=(open%w)%2?w:1;
            int u=open-offset,v=open+offset,n=0;
            while(u!=v) {
                int& p=from.depth[u]>=from.depth[v]?u:v;
                if(((p%w+p/w)%2) && partial[p]=='?' && rng()%++n==0)close=p;
                p=from.parent[p];
            }
            if(n)return true;
        }
        return false;
    }

    void record(const vector<char>& grid,const Paths& s,unordered_set<uint64_t>& seen,
                int fuel,double* votes,int* stats) const {
        ++stats[0];stats[3]=min(stats[3],s.error);
        if(s.error)return;
        ++stats[1];
        uint64_t hash=1469598103934665603ULL;
        for(int p:doors){hash^=uint64_t(grid[p]=='#');hash*=1099511628211ULL;}
        if(!seen.insert(hash).second)return;
        ++stats[2];
        for(int a=0;a<4;++a)if(grid[pos+shift[a]]!='#') {
            double* row=votes+5*a;
            ++row[0];row[1]+=gauge(s,0,a)<fd;row[2]+=gauge(s,0,a)==fd;
            row[3]+=gauge(s,1,a)<rd;row[4]+=next(s,goal,a)>fuel-1;
        }
    }
};
}

extern "C" __declspec(dllexport) int conditioned_trees(const char* board,int w,int h,int pos,int prev,int goal,
        int fd,int rd,int pf,int pr,int fuel,int count,unsigned seed,double* out,int* stats) {
    fill(out,out+80,0.);fill(stats,stats+8,0);stats[3]=stats[7]=9999;
    if(w<5||h<5||count<4)return 0;
    GaugeTree scene{w,h,pos,prev,goal,fd,rd,pf,pr,{-w,1,w,-1},{},vector<char>(board,board+w*h)};
    scene.partial[goal]='B';
    int f=0,r=2;
    for(int p=0;p<w*h;++p) {
        if(scene.partial[p]=='F'){if(f>=2)return -1;scene.marker[f++]=p;}
        if(scene.partial[p]=='R'){if(r>=4)return -1;scene.marker[r++]=p;}
    }
    if(f!=2||r!=4)return -1;scene.marker[4]=goal;
    if(!scene.compatible())return 0;
    mt19937 independent(seed),rng(seed+28913);
    unordered_set<uint64_t> seen[2];
    vector<char> grid;
    for(int i=0;i<count;++i) {
        if(!scene.draw(independent,i,grid))return 0;
        scene.record(grid,scene.inspect(grid),seen[0],fuel,out,stats);
    }
    for(int chain=0;chain<4;++chain) {
        if(!scene.draw(rng,chain,grid))return -2;
        auto current=scene.inspect(grid);
        int n=count/4+(chain<count%4);
        scene.record(grid,current,seen[1],fuel,out+40,stats+4);
        for(int i=1;i<n;++i) {
            int opener=-1,closer=-1;
            if(!scene.propose(grid,current,rng,opener,closer)) {
                scene.record(grid,current,seen[1],fuel,out+40,stats+4);continue;
            }
            grid[opener]='.';grid[closer]='#';
            auto candidate=scene.inspect(grid);
            scene.record(grid,candidate,seen[1],fuel,out+40,stats+4);
            double temperature=chain%2==0?(i<n/3?1.8:.45):(i%24<5?2.8:.8);
            if(candidate.error<=current.error || generate_canonical<double,32>(rng)<exp((current.error-candidate.error)/temperature))
                current=move(candidate);
            else {grid[opener]='#';grid[closer]='.';}
        }
    }
    for(int m=0;m<2;++m)for(int a=0;a<8;++a) {
        double* row=out+40*m+5*a;
        if(row[0])for(int k=1;k<5;++k)row[k]/=row[0];
    }
    return 1;
}
