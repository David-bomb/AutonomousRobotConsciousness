// Sum exact-length, non-backtracking walks with learned local shortest-path transitions.
#include "paths.cpp"
#include <unordered_map>
namespace {
constexpr int FAMS=5, PAR=4, IN=9, SHAPES=256;
static float counts[FAMS][PAR][IN][SHAPES][8]{}, frequency[FAMS][PAR][SHAPES]{};
constexpr int opposite[]={2,3,0,1,6,7,4,5};
int parity(int p,int w){return (p%w%2)+2*(p/w%2);}
struct Sample{
    int seen=0,open=0;
    Sample(const char* m,int w,int h,int p){
        int x=p%w,y=p/w;
        for(int a=0;a<8;a++){int xx=x+dx[a],yy=y+dy[a];
            char c=(xx<=0||xx>=w-1||yy<=0||yy>=h-1)?'#':m[xx+yy*w];
            if(c!='?')seen|=1<<a;
            if(c!='?'&&c!='#')open|=1<<a;
        }
    }
};
struct Weights {double v[9][8]{};};
struct Local{
    Board board;
    vector<array<int,8>> possible;
    vector<Weights> transitions;
    array<double,4> family{};
    Local(const char* m,int w,int h):board(m,w,h),possible(w*h),transitions(w*h){
        for(int p=0;p<w*h;p++)if(board.road(p)){
            Sample s(m,w,h,p);if(s.seen!=255)continue;int k=parity(p,w);
            for(int f=0;f<4;f++){
                double total=0.;for(float n:frequency[f][k])total+=n;
                family[f]+=.16*log((frequency[f][k][s.open]+.5)/(total+128.));
            }
        }
        double peak=*max_element(family.begin(),family.end()),sum=0.;
        for(double& f:family){f=exp(f-peak);sum+=f;}for(double& f:family)f/=sum;
        unordered_map<int,Weights> cache;
        for(int p=0;p<w*h;p++){
            possible[p].fill(-1);if(!board.inside(p)||m[p]=='#')continue;
            Sample s(m,w,h,p);int k=parity(p,w);
            for(int a=0;a<8;a++){
                int v=p+dx[a]+dy[a]*w;
                if(board.inside(v)&&m[v]!='#'&&m[p+dx[a]]!='#'&&m[p+dy[a]*w]!='#')possible[p][a]=v;
            }
            int key=(k*256+s.seen)*256+s.open;
            auto cached=cache.find(key);
            if(cached==cache.end()){
                Weights tab;int missing=255^s.seen;
                for(int prev=0;prev<9;prev++){
                    double raw[FAMS][8]{},z[FAMS]{};
                    for(int extra=missing;;extra=(extra-1)&missing){
                        int mask=s.open|extra;
                        for(int f=0;f<FAMS;f++)for(int a=0;a<8;a++)raw[f][a]+=counts[f][k][prev][mask][a];
                        if(extra==0)break;
                    }
                    for(int f=0;f<FAMS;f++)for(double x:raw[f])z[f]+=x;
                    for(int a=0;a<8;a++){
                        if(prev<8 && a==opposite[prev])continue;
                        double prior=(raw[4][a]+.001)/(z[4]+.008);
                        for(int f=0;f<4;f++)tab.v[prev][a]+=family[f]*(raw[f][a]+6*prior)/(z[f]+6);
                    }
                }
                cached=cache.emplace(key,tab).first;
            }
            transitions[p]=cached->second;
        }
    }
    vector<int> optimistic(int site)const{
        int n=board.w*board.h;vector<int> d(n,inf),q{site};d[site]=0;
        for(size_t i=0;i<q.size();i++)for(int v:possible[q[i]])if(v>=0&&d[v]>d[q[i]]+1){d[v]=d[q[i]]+1;q.push_back(v);}
        return d;
    }
};
}
extern "C" __declspec(dllexport) void grammar_sample(const char* grid,int w,int h,int family,int ntarget,unsigned seed){
    Board b(grid,w,h);vector<int> cells;vector<int> masks(w*h);mt19937 random(seed);
    for(int p=0;p<w*h;p++)if(b.road(p)){cells.push_back(p);int k=parity(p,w);
        masks[p]=Sample(grid,w,h,p).open;frequency[family][k][masks[p]]++;frequency[4][k][masks[p]]++;}
    shuffle(cells.begin(),cells.end(),random);
    for(int j=0;j<min(ntarget,int(cells.size()));j++){auto lengths=b.dist(cells[j]);
        for(int p:cells){int d=lengths[p];if(!d||d>48)continue;
            int downs[8],incoming[9]={8},nd=0,ni=1;
            for(int a=0;a<8;a++){int v=b.known[p][a];if(v<0)continue;
                if(lengths[v]==d-1)downs[nd++]=a;
                if(lengths[v]==d+1)incoming[ni++]=opposite[a];
            }
            int k=parity(p,w);float weight=1.f/max(1,nd);
            for(int s=0;s<ni;s++)for(int t=0;t<nd;t++){
                int prev=incoming[s],a=downs[t];counts[family][k][prev][masks[p]][a]+=weight;
                counts[4][k][prev][masks[p]][a]+=weight;
            }
        }
    }
}
extern "C" __declspec(dllexport) int grammar_io(const char* name,int write){
    if(write){ofstream o(name,ios::binary);o.write((const char*)counts,sizeof(counts));o.write((const char*)frequency,sizeof(frequency));return o?1:0;}
    ifstream i(name,ios::binary);i.read((char*)counts,sizeof(counts));i.read((char*)frequency,sizeof(frequency));return i?1:0;
}
extern "C" __declspec(dllexport) void grammar_forecast(const char* grid,int w,int h,int p,int prev,
        const int* sites,const int* now,const int* old,double* out){
    fill(out,out+32,0.);const Local world(grid,w,h);auto& b=world.board;
    auto start=b.dist(p),before=b.dist(prev),from=world.optimistic(p);
    array<vector<int>,2> known;
    for(int k=0;k<2;k++){
        known[k]=b.dist(sites[2*k]);auto d=b.dist(sites[2*k+1]);for(int u=0;u<w*h;u++)known[k][u]=min(known[k][u],d[u]);
    }
    for(int kind=0;kind<2;kind++){
        int d=now[kind],other=1-kind;if(d<1||d>48)continue;
        for(int s:{2*kind,2*kind+1}){
            int site=sites[s];auto to=world.optimistic(site);
            if(to[p]>d||start[site]<d||(old[kind]>=0&&before[site]<old[kind]))continue;
            vector<vector<int>> layers(d+1);
            for(int u=0;u<w*h;u++)if(from[u]+to[u]<=d)for(int t=from[u];t<=d-to[u];t++){
                int rem=d-t;
                if(start[u]<t||known[kind][u]<rem||(old[kind]>=0&&before[u]+rem<old[kind]))continue;
                if(t+known[other][u]<now[other] || (old[other]>=0&&before[u]+known[other][u]<old[other]))continue;
                if((u==p)!=(t==0)||(u==site)!=(t==d))continue;
                layers[t].push_back(u);
            }
            if(layers[d].empty())continue;
            using State=array<double,9>;
            vector<State> first(w*h),second(w*h);first[site].fill(1.);
            for(int t=d-1;t>=1;t--){
                for(int u:layers[t]){
                    auto& value=second[u];value.fill(0.);
                    for(int a=0;a<8;a++){int v=world.possible[u][a];if(v<0||!first[v][a])continue;
                        double next=first[v][a];auto& q=world.transitions[u];
                        for(int prev_a=0;prev_a<8;prev_a++)value[prev_a]+=q.v[prev_a][a]*next;
                    }
                }
                for(int u:layers[t+1])first[u].fill(0.);
                first.swap(second);
            }
            for(int a=0;a<8;a++){int v=b.known[p][a];if(v<0)continue;
                double mass=first[v][a]*world.transitions[p].v[8][a];out[a*4+kind]+=mass;
                out[a*4+2+kind]=max(out[a*4+2+kind],mass);
            }
        }
    }
}
