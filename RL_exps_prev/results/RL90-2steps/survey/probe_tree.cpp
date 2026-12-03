// Empirical observation trees for navigating to a service with finite probe budget.
#include "paths.cpp"
#include <unordered_map>
#include <functional>
#include <cstring>
namespace {
constexpr int horizon=7,keep_routes=144,B=4;
struct Route{uint8_t act[horizon]{},window[horizon]{};};
struct Reservoir{uint32_t seen=0;vector<Route> routes;};
std::unordered_map<int,Reservoir> samples;
uint8_t turn_mask(uint8_t bits,int t,bool reverse=false){
    int out=0;
    for(int a=0;a<8;a++)if(bits&(1<<a))out|=1<<(reverse?inverse[t][a]:actions[t][a]);
    return uint8_t(out);
}
struct Node{
    double leaf=0.;
    vector<pair<int,int>> branches;
    array<double,B+1> value{};
};
struct Tree{
    vector<Node> nodes{1};
    double root[8][B+1]{};
    int child(int n,int key){
        for(auto x:nodes[n].branches)if(x.first==key)return x.second;
        int next=int(nodes.size());nodes[n].branches.push_back({key,next});nodes.emplace_back();return next;
    }
    void calc(){
        for(int i=int(nodes.size())-1;i>=0;i--){
            auto& node=nodes[i];double returns[8][B+1]{};int mask=0;
            for(auto edge:node.branches){
                int a=edge.first>>8;mask|=1<<a;
                for(int j=0;j<=B;j++)returns[a][j]+=nodes[edge.second].value[j];
            }
            if(!mask){node.value.fill(node.leaf);continue;}
            if(!(mask&(mask-1))&&i!=0){
                int a=0;while(!(mask&(1<<a)))++a;
                for(int j=0;j<=B;j++)node.value[j]=node.leaf+returns[a][j];
                continue;
            }
            double memo[256][B+1];for(auto& row:memo)std::fill(row,row+B+1,-1.);
            auto best=[&](auto&& rec,int available,int budget)->double{
                if(!available||budget<0)return 0.;
                auto& result=memo[available][budget];if(result>=0.)return result;
                result=0.;
                for(int a=0;a<8;a++)if(available&(1<<a))
                    result=std::max(result,returns[a][budget]+rec(rec,available&~(1<<a),budget-1));
                return result;
            };
            for(int j=0;j<=B;j++){
                node.value[j]=node.leaf+best(best,mask,j);
                if(!i)for(int a=0;a<8;a++)
                    root[a][j]=node.leaf+returns[a][j]+best(best,mask&~(1<<a),j-1);
            }
        }
    }
};
}
extern "C" __declspec(dllexport) void train_probe_routes(const char* grid,int w,int h,unsigned seed,int target_count){
    init();Board b(grid,w,h);std::mt19937 local(seed);
    vector<int> points,targets;
    vector<uint8_t> windows(w*h);
    for(int p=0;p<w*h;p++)if(b.road(p)){
        points.push_back(p);
        if(grid[p]=='F'||grid[p]=='R')targets.push_back(p);
        for(int a=0;a<8;a++)if(b.road(p+dx[a]+w*dy[a]))windows[p]|=1<<a;
    }
    std::shuffle(points.begin(),points.end(),local);
    for(int p:points){
        if(int(targets.size())>=target_count)break;
        if(std::find(targets.begin(),targets.end(),p)==targets.end())targets.push_back(p);
    }
    for(int target:targets){
        auto dist=b.dist(target);vector<int> next(w*h,-1);
        for(int p:points)if(dist[p]>0&&dist[p]<=42){
            int count=0;
            for(int a=0;a<8;a++){int v=b.known[p][a];if(v>=0&&dist[v]==dist[p]-1&&local()%++count==0)next[p]=a;}
        }
        for(int p:points){
            if(dist[p]<1||dist[p]>42)continue;
            auto s=align(p%w,p/w,target%w-p%w,target/w-p/w,dist[p]);
            auto& bucket=samples[s.key];int num=++bucket.seen;
            int slot=num<=keep_routes?num-1:int(local()%num);if(slot>=keep_routes)continue;
            Route route;int cur=p;
            for(int j=0;j<std::min(horizon,dist[p]);j++){
                int a=next[cur];route.act[j]=uint8_t(actions[s.t][a]);
                route.window[j]=turn_mask(windows[cur],s.t);cur=b.known[cur][a];
            }
            if(slot==int(bucket.routes.size()))bucket.routes.push_back(route);else bucket.routes[slot]=route;
        }
    }
}
extern "C" __declspec(dllexport) int probe_tree_io(const char* path,int writing){
    init();
    if(writing){
        ofstream out(path,ios::binary);
        vector<int> keys;for(auto& g:samples)keys.push_back(g.first);sort(keys.begin(),keys.end());
        for(int key:keys){auto& b=samples[key];int header[]={key,int(b.seen),int(b.routes.size())};
            out.write((char*)header,sizeof(header));out.write((char*)b.routes.data(),b.routes.size()*sizeof(Route));}
        return out?int(keys.size()):-1;
    }
    ifstream in(path,ios::binary);samples.clear();int hdr[3];
    while(in.read((char*)hdr,sizeof(hdr))){if(hdr[2]<1||hdr[2]>keep_routes||hdr[2]>hdr[1])return -1;
        auto& b=samples[hdr[0]];b.seen=hdr[1];b.routes.resize(hdr[2]);
        if(!in.read((char*)b.routes.data(),b.routes.size()*sizeof(Route)))return -1;}
    return int(samples.size());
}
extern "C" __declspec(dllexport) void probe_tree_forecast(const char* grid,int w,int h,int pos,int prev,int goal,
        const int* markers,const int* now,const int* old,double* out){
    std::fill(out,out+2*8*(B+3),0.);
    Board known(grid,w,h);auto past=known.dist(prev);
    for(int k=0;k<2;k++){
        int length=now[k];if(length<1||length>42)continue;
        Tree tree;double total=0,ss=0;
        for(int j=0;j<2;j++){
            int target=markers[2*k+j];auto s=align(pos%w,pos/w,target%w-pos%w,target/w-pos/w,length);
            auto it=samples.find(s.key);if(it==samples.end())continue;
            auto& b=it->second;double weight=double(b.seen)/b.routes.size();
            for(auto& rec:b.routes){
                int cur=pos,acts[horizon],windows[horizon];bool good=true;
                int stop=std::min(horizon,length);
                for(int z=0;z<stop&&good;z++){
                    int bits=turn_mask(rec.window[z],s.t,true),a=inverse[s.t][rec.act[z]];
                    if(cur==markers[2*k]||cur==markers[2*k+1]||!known.inside(cur)){good=false;break;}
                    for(int n=0;n<8;n++){
                        int v=cur+dx[n]+w*dy[n];
                        bool inside=known.inside(v);
                        bool disclosed=!inside||grid[v]!='?'||v==goal;
                        bool open=inside&&grid[v]!='#';
                        if(disclosed&&bool(bits&(1<<n))!=open){good=false;break;}
                    }
                    if(old[k]>=0&&past[cur]+length-z<old[k])good=false;
                    acts[z]=a;windows[z]=bits;cur+=dx[a]+w*dy[a];
                }
                if(!good||!known.inside(cur)||(stop==length&&cur!=target))continue;
                int node=0;
                for(int z=0;z<stop;z++){
                    int next_window=z+1<stop?windows[z+1]:0;
                    node=tree.child(node,256*acts[z]+next_window);
                }
                tree.nodes[node].leaf+=weight;total+=weight;ss+=weight*weight;
            }
        }
        if(total>0){tree.calc();for(int a=0;a<8;a++){
            double* v=out+(k*8+a)*(B+3);
            for(int b=0;b<=B;b++)v[b]=tree.root[a][b]/total;
            v[B+1]=total*total/ss;v[B+2]=std::log1p(total);
        }}
    }
}
extern "C" __declspec(dllexport) void check_probe_tree(const uint8_t* actions_in,const uint8_t* windows,
        const double* mass,int n,int depth,double* out){
    Tree tree;
    for(int i=0;i<n;i++){
        int node=0;
        for(int j=0;j<depth;j++){
            int sig=j+1==depth?0:windows[i*depth+j+1];
            node=tree.child(node,256*actions_in[i*depth+j]+sig);
        }
        tree.nodes[node].leaf+=mass[i];
    }
    tree.calc();for(int a=0;a<8;a++)for(int b=0;b<=B;b++)out[a*(B+1)+b]=tree.root[a][b];
}
