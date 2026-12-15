// Conditional versions of the two pure-tree growth laws in make_hard_maps.py.
#include "paths.cpp"
#include <numeric>

namespace {
struct Need {
    vector<int> parent;
    explicit Need(int n):parent(n){iota(parent.begin(),parent.end(),0);}
    int root(int u){while(parent[u]!=u){parent[u]=parent[parent[u]];u=parent[u];}return u;}
    bool link(int a,int b){a=root(a);b=root(b);if(a==b)return false;parent[b]=a;return true;}
};
struct Arc {int v,mid;};
struct Shape {
    int w,h,n;
    vector<int> centres,group;
    vector<vector<Arc>> adj;
    vector<char> fixed;
    bool valid=true;
    Shape(const char* raw,int W,int H):w(W),h(H),n((W/2)*(H/2)),group(n),adj(n),fixed(raw,raw+W*H){
        Need forest(n);
        auto open=[](char c){return c!='#' && c!='?';};
        for(int y=0;y<h;y++)for(int x=0;x<w;x++){
            int p=y*w+x;
            if(x==0||y==0||x==w-1||y==h-1||(!(x%2)&&!(y%2))){if(open(raw[p]))valid=false;continue;}
            if(!(x%2&&y%2))continue;
            if(raw[p]=='#')valid=false;
            int u=(y/2)*(w/2)+x/2;centres.push_back(p);
            for(int d=0;d<4;d++){
                int xx=x+2*dx[d],yy=y+2*dy[d];
                if(xx<=0||yy<=0||xx>=w-1||yy>=h-1)continue;
                int v=(yy/2)*(w/2)+xx/2,mid=p+dy[d]*w+dx[d];
                adj[u].push_back({v,mid});
                if(u<v&&open(raw[mid])&&!forest.link(u,v))valid=false;
            }
        }
        for(int u=0;u<n;u++)group[u]=forest.root(u);
    }
    bool sample(mt19937& rng,bool branching,vector<char>&grid,double& logw) const {
        if(!valid)return false;
        grid.assign(w*h,'#');logw=0.;
        vector<char> visited(n),touched(n);
        int root=uniform_int_distribution<int>(0,n-1)(rng);
        vector<int> front{root},choices;choices.reserve(n);
        vector<int> rawcounts(n),counts(n);
        vector<array<Arc,4>> options(n);
        visited[root]=touched[group[root]]=1;grid[centres[root]]='.';
        for(int j=1;j<n;j++){
            int live=0,selected=-1;
            choices.clear();
            for(int i=int(front.size())-1;i>=0;i--){
                int p=front[i],k=0,all=0;
                for(auto a:adj[p])if(!visited[a.v]){
                    all++;
                    char c=fixed[a.mid];
                    if(c!='#'&&(c!='?'||!touched[group[a.v]]))options[p][k++]=a;
                }
                if(!all){if(!branching)front.pop_back();continue;}
                rawcounts[p]=all;counts[p]=k;live++;
                if(k)choices.push_back(p);
                if(!branching)break;
            }
            if(choices.empty())return false;
            selected=choices[uniform_int_distribution<int>(0,int(choices.size())-1)(rng)];
            if(int(choices.size())!=live)logw+=log(double(choices.size())/live);
            if(counts[selected]!=rawcounts[selected])logw+=log(double(counts[selected])/rawcounts[selected]);
            Arc a=options[selected][uniform_int_distribution<int>(0,counts[selected]-1)(rng)];
            grid[a.mid]=grid[centres[a.v]]='.';visited[a.v]=touched[group[a.v]]=1;front.push_back(a.v);
        }
        return true;
    }
};
}

extern "C" __declspec(dllexport) int native_growth(const char* memory,int w,int h,int family,
        unsigned seed,int n,unsigned char* layouts,double* logs){
    if(w<3||h<3||w%2==0||h%2==0||(family!=0&&family!=1)||n<0)return -1;
    Shape model(memory,w,h);mt19937 rng(seed);vector<char> grid;int k=0;
    for(int i=0;i<n;i++){
        double logw;
        if(!model.sample(rng,family!=0,grid,logw))continue;
        for(int p=0;p<w*h;p++){
            if(memory[p]!='?' && ((grid[p]=='#')!=(memory[p]=='#')))return -2;
        }
        copy(grid.begin(),grid.end(),layouts+k*w*h);logs[k++]=logw;
    }
    return k;
}

// Return both current/previous distances and the eight changes for the current move.
extern "C" __declspec(dllexport) int growth_gauges(const unsigned char* maps,int w,int h,
        int count,int p,int prev,const int* sites,int* out){
    for(int k=0;k<count;k++){
        const auto m=maps+k*w*h;
        auto road=[&](int q){return q>=0&&q<w*h&&m[q]!='#';};
        auto step=[&](int u,int j){
            int x=u+dx[j],y=u+dy[j]*w,q=u+dx[j]+dy[j]*w;
            return road(q)&&road(x)&&road(y)?q:-1;
        };
        vector<int> dist(w*h),queue;queue.reserve(w*h);
        for(int s=0;s<2;s++){
            fill(dist.begin(),dist.end(),-1);queue.clear();
            for(int j=0;j<2;j++){
                int z=sites[2*s+j];if(!road(z))return -1;
                dist[z]=0;queue.push_back(z);
            }
            for(size_t j=0;j<queue.size();j++){
                int u=queue[j];for(int a=0;a<8;a++){
                    int q=step(u,a);
                    if(q>=0&&dist[q]<0){dist[q]=dist[u]+1;queue.push_back(q);}
                }
            }
            auto z=out+(k*2+s)*10;
            z[0]=dist[p];z[1]=dist[prev];
            for(int a=0;a<8;a++){int q=step(p,a);z[2+a]=q<0?9:dist[q]-dist[p];}
        }
    }
    return 1;
}
