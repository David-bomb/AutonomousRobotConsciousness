// A pure inverse program. Input bytes are solely the current BlindView memory.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <tuple>
#include <vector>

constexpr int dx[8]={0,1,0,-1,1,1,-1,-1},dy[8]={-1,0,1,0,-1,1,1,-1};
struct Board {
    int w,h,n,goal; const char *now;
    int at(int x,int y) const {return x<0||x>=w||y<0||y>=h?-1:y*w+x;}
    int go(int u,int a) const {return at(u%w+dx[a],u/w+dy[a]);}
    static bool road(char c){return c=='.'||c=='F'||c=='R'||c=='B';}
    static int kind(char c){return c=='F'?1:c=='R'?2:0;}
    int dest(const char *m,int u,int a) const {
        int d=go(u,a);if(d<0||!road(m[d]))return -1;
        if(dx[a]&&dy[a]&&(!road(m[at(u%w+dx[a],u/w)])||!road(m[at(u%w,u/w+dy[a])])))return -1;
        return d;
    }
    template<class Fn> void window(int u,Fn fn) const {
        for(int y=std::max(0,u/w-1);y<=std::min(h-1,u/w+1);++y)
            for(int x=std::max(0,u%w-1);x<=std::min(w-1,u%w+1);++x)fn(y*w+x);
    }
    int cheb(int u,int v) const {return std::max(std::abs(u%w-v%w),std::abs(u/w-v/w));}
    int pick(const char *m,int u,int last,int moved) const {
        int best=-100000,besta=0;
        for(int a=0;a<8;++a){int d=dest(m,u,a);if(d<0)continue;if(d==goal)return a;
            int extra=0;window(d,[&](int v){extra+=m[v]=='?';});
            int reverse=last>=0&&moved&&dx[a]==-dx[last]&&dy[a]==-dy[last];
            int value=4*(cheb(u,goal)-cheb(d,goal))+3*extra+(kind(m[d])>0)-2*reverse;
            if(value>best){best=value;besta=a;}
        }
        return besta;
    }
};
extern "C" __declspec(dllexport) int p76_action(const char *m,int w,int h,int p,int goal,int last,int moved){
    return Board{w,h,w*h,goal,m}.pick(m,p,last,moved);
}
// Per cell columns: start, distance to q, compatible, unresolved, last-type predictions,
// control last type, observed prefix visit-mask (unions), number of matched stopping states.
extern "C" __declspec(dllexport) int p76_inverse(const char *m,int w,int h,int p,int goal,int last,int moved,
                                                  int cap,int ticks,int *out,int *summary){
    Board b{w,h,w*h,goal,m};int n=b.n;std::fill(out,out+9*n,0);std::fill(summary,summary+5,0);
    int known=0;std::vector<char> center(n),initial(n,'?');
    for(int u=0;u<n;++u){if(Board::kind(m[u]))initial[u]=m[u];else known+=m[u]!='?';
        if(!Board::road(m[u])||u==goal)continue;
        bool full=true;b.window(u,[&](int v){full=full&&m[v]!='?';});center[u]=full;
    }
    bool switched=known>=18;summary[0]=switched;
    int q=p;
    if(last>=0&&moved){q=b.at(p%w-dx[last],p/w-dy[last]);if(q<0||b.dest(m,q,last)!=p)return 1;}
    if(last>=0&&!moved&&b.dest(m,p,last)>=0)return 2;
    if(!center[p]||!center[q])return 3;
    std::vector<int> dist(n,-1),par(n,-1),queue{q};dist[q]=0;
    for(size_t i=0;i<queue.size();++i){int u=queue[i];for(int a=0;a<8;++a){
        int v=b.dest(m,u,a);if(v>=0&&center[v]&&dist[v]<0){dist[v]=dist[u]+1;par[v]=u;queue.push_back(v);}
    }}
    summary[1]=(int)queue.size();
    std::vector<char> observable(n,0);for(int u:queue)b.window(u,[&](int v){observable[v]=1;});
    for(int u=0;u<n;++u)if(m[u]!='?'&&!Board::kind(m[u])&&!observable[u])return 4;
    std::vector<int> starts;for(int u:queue)if(m[u]=='.'&&(last>=0||u==p))starts.push_back(u);
    std::sort(starts.begin(),starts.end(),[&](int a,int c){return dist[a]!=dist[c]?dist[a]>dist[c]:a<c;});
    auto suffix=[&](int u,int k){
        while(u!=q){u=par[u];if(Board::kind(m[u]))k=Board::kind(m[u]);}
        if(last>=0&&moved&&Board::kind(m[p]))k=Board::kind(m[p]);
        return k;
    };
    for(size_t i=0;i<starts.size();++i){
        int s=starts[i],*r=out+9*s;r[0]=1;r[1]=dist[s];r[5]=suffix(s,0);
        auto record=[&](int predicted,int visits){
            r[2]=1;r[4]|=1<<predicted;r[6]|=visits;r[8]=r[7]?(r[8]&visits):visits;++r[7];
        };
        if((int)i>=cap){r[3]=1;continue;}
        std::vector<char> mem=initial;int observed=0,u=s,prev=-1,mv=-1,k=0,vis=0;
        std::vector<std::array<int,6>> seen;
        for(int t=0;;++t){
            bool valid=true;b.window(u,[&](int v){
                if(m[v]=='?'){valid=false;return;}
                if(mem[v]=='?'){mem[v]=m[v];++observed;}
            });
            if(!valid)break;
            bool same=(u==p&&observed==known&&prev==last&&mv==moved);
            if(!switched&&same)record(k,vis);
            if(observed>=18){
                if(switched&&dist[u]>=0){
                    if(same)record(k,vis);
                    // A nonempty suffix traversing the component can account for every unseen ordinary cell.
                    if(last>=0)record(suffix(u,k),vis);
                }
                break;
            }
            std::array<int,6> sig{u,observed,prev,mv,k,vis};
            if(std::find(seen.begin(),seen.end(),sig)!=seen.end())break;
            seen.push_back(sig);
            if(t>=ticks){r[3]=1;break;}
            int a=b.pick(mem.data(),u,prev,mv),d=b.dest(mem.data(),u,a);prev=a;mv=d>=0;
            if(d>=0){if(d==goal)break;u=d;
                if(Board::kind(m[u])){k=Board::kind(m[u]);vis|=1<<(k-1);}
            }
        }
        if(!r[2]&&!r[3])++summary[2];
    }
    summary[3]=(int)starts.size();summary[4]=known;
    return starts.empty()?5:0;
}
