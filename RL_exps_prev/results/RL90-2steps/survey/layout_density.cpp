// Full-layout statistics for learned importance weighting. The active hidden layout is never an inference argument.
#include "capacity_worlds.cpp"
#include "density_draw.inc"

namespace {
struct GrowthTree {
    int cols,rows,n;bool tree=true;
    vector<vector<int>> lattice,children;
    GrowthTree(const char* flat,int w,int h):cols(w/2),rows(h/2),n(cols*rows),lattice(n),children(n){
        int edges=0;
        for(int y=0;y<h;y++)for(int x=0;x<w;x++){
            bool open=flat[y*w+x]!='#';
            if((x*y==0||x==w-1||y==h-1||(!(x%2)&&!(y%2))) && open)tree=false;
            if((x%2)&&(y%2)&&!open)tree=false;
        }
        for(int u=0;u<n;u++)for(int a=0;a<4;a++){
            int x=u%cols,y=u/cols,vx=x+dx[a],vy=y+dy[a];
            if(vx<0||vx>=cols||vy<0||vy>=rows)continue;
            int v=vy*cols+vx;lattice[u].push_back(v);
            if(flat[(2*y+1+dy[a])*w+2*x+1+dx[a]]!='#'){children[u].push_back(v);edges++;}
        }
        tree &= edges==2*(n-1);
        if(tree){
            vector<int> enter(n,-1),leave(n);int clock=0;
            tree=visit(0,-1,enter,leave,clock)&&clock==n;
        }
    }
    bool visit(int u,int from,vector<int>&enter,vector<int>&leave,int&clock)const{
        enter[u]=clock++;
        for(int v:children[u])if(v!=from){if(enter[v]>=0||!visit(v,u,enter,leave,clock))return false;}
        leave[u]=clock;return true;
    }
    double log_probability(int root)const{
        int clock=0;vector<int> enter(n,-1),leave(n);
        if(!tree||!visit(root,-1,enter,leave,clock)||clock!=n)return -1e30;
        auto below=[&](int a,int b){return enter[a]<=enter[b]&&enter[b]<leave[a];};
        double result=0;
        for(int u=0;u<n;u++){
            array<int,4> count{};
            for(int v:lattice[u]){
                if(below(v,u))continue;
                if(!below(u,v))return -1e30;
                bool located=false;
                for(size_t j=0;j<children[u].size();j++){
                    int child=children[u][j];
                    if(below(u,child)&&below(child,v)){count[j]++;located=true;break;}
                }
                if(!located)return -1e30;
            }
            for(int c:count)if(c>1)result-=log(double(c));
        }
        return result;
    }
};
}

extern "C" __declspec(dllexport) int dfs_logprob(const char* tiles,int w,int h,double* out){
    GrowthTree tree(tiles,w,h);
    for(int root=0;root<tree.n;root++)out[root]=tree.log_probability(root);
    return tree.n;
}

extern "C" __declspec(dllexport) int density_features(const char* tiles,int w,int h,int pos,int fuel,int hp,
        int horizon,double* features,int* actions){
    vector<char> grid(tiles,tiles+w*h);array<int,5> sites{};int nf=0,nr=2;
    for(int p=0;p<w*h;p++){
        if(grid[p]=='F'&&nf<2)sites[nf++]=p;
        if(grid[p]=='R'&&nr<4)sites[nr++]=p;
        if(grid[p]=='B')sites[4]=p;
    }
    if(nf!=2||nr!=4||!sites[4])return -1;
    GrowthTree tree(tiles,w,h);FieldReadings world(grid,w,h,sites);
    vector<double> v;int centers=tree.n,open=0,intersections=0,leaves=0;array<int,5> degree{};
    double boundary_leaves=0,turn=0,straight=0,near_goal=0,local_branch=0;
    for(int p=0;p<w*h;p++)if(grid[p]!='#'){
        int x=p%w,y=p/w;open++;
        if(!(x%2)&&!(y%2))intersections++;
        if(x%2&&y%2){
            int mask=0,d=0;for(int a=0;a<4;a++)if(world.b.known[p][a]>=0){mask|=1<<a;d++;}
            degree[d]++;
            if(d==1){leaves++;boundary_leaves+=x<=3||y<=3||x>=w-4||y>=h-4;}
            if(d==2){if(mask==5||mask==10)straight++;else turn++;}
            if(d>=3 && abs(x-pos%w)+abs(y-pos/w)<=8)local_branch++;
            near_goal+=world.g[p]<20;
        }
    }
    v={double(open)/(w*h),double(intersections)/centers,double(leaves)/centers,boundary_leaves/max(leaves,1),
       turn/centers,straight/centers,double(degree[3])/centers,double(degree[4])/centers,local_branch/24,near_goal/centers};
    for(int k=0;k<5;k++){
        auto d=world.b.dist(sites[k]);double mean=0,second=0;int count=0;
        for(int p=0;p<w*h;p++)if(grid[p]!='#' && d[p]<inf){mean+=d[p];second+=d[p]*d[p];count++;}
        v.push_back(double(count)/open);v.push_back(mean/max(count,1)/(w+h));v.push_back(sqrt(second/max(count,1))/(w+h));
    }
    for(int i:{0,2}){
        auto a=world.b.dist(sites[i]),b=world.b.dist(sites[i+1]);
        v.push_back(min(min(a[pos],b[pos]),128)/64.);v.push_back(min(max(a[pos],b[pos]),128)/64.);
        v.push_back(min(a[sites[i+1]],128)/64.);
        v.push_back(min(min(a[sites[4]],b[sites[4]]),128)/64.);
    }
    v.push_back(min(world.g[pos],128)/64.);
    int roots=0;double sum=0;
    if(tree.tree)for(int root=0;root<tree.n;root++){
        double lp=tree.log_probability(root);
        if(lp>-1e29){roots++;sum+=exp(lp);}
    }
    v.push_back(tree.tree);v.push_back(roots>0);v.push_back(roots?log(sum/tree.n)/tree.n:0.);
    copy(v.begin(),v.end(),features);
    if(horizon){
        ServiceCapacity capacity(world.b,sites,true);
        for(int phase=0;phase<2;phase++)for(int a=0;a<8;a++)actions[8*phase+a]=capacity.after(pos,a,fuel,hp,phase);
    }
    return int(v.size());
}
