// Necessary ancestry constraints for pure DFS generation, checked on revealed tree components.
#include "mixed_worlds.cpp"

namespace {
struct DepthForest {
    int w,h,cols,rows,n;
    bool consistent=true;
    vector<array<int,4>> neighbour;
    vector<vector<int>> required;
    vector<int> enter,leave,parent,group,allowed,vertices,roots;
    vector<int> component_size,entry_count;

    DepthForest(const vector<char>& m,int width,int height):w(width),h(height),cols(w/2),rows(h/2),n(cols*rows),
            neighbour(n),required(n),enter(n,-1),leave(n),parent(n,-1),group(n,-1),allowed(n){
        if(!(w%2)||!(h%2)||w<5||h<5){consistent=false;return;}
        for(int y=0;y<h;y++)for(int x=0;x<w;x++){
            bool known=m[y*w+x]!='?' && m[y*w+x]!='#';
            if(known && (!x||!y||x==w-1||y==h-1||(!(x%2)&&!(y%2)))){consistent=false;return;}
            if(x%2 && y%2 && m[y*w+x]=='#'){consistent=false;return;}
        }
        for(int u=0;u<n;u++){
            neighbour[u].fill(-1);
            for(int a=0;a<4;a++){
                int x=u%cols+dx[a],y=u/cols+dy[a];
                if(x<0||x>=cols||y<0||y>=rows)continue;
                int v=y*cols+x;neighbour[u][a]=v;
                char door=m[(pixel(u)+pixel(v))/2];
                if(door!='?' && door!='#')required[u].push_back(v);
            }
        }
        for(int u=0;u<n;u++)if(enter[u]<0){
            roots.push_back(u);int g=int(roots.size())-1;
            visit(u,-1,g);component_size.push_back(leave[u]-enter[u]);
        }
        if(!consistent)return;
        vector<int> delta(n+1);
        auto interval=[&](int u,int value){delta[enter[u]]+=value;delta[leave[u]]-=value;};
        for(int u=0;u<n;u++)for(int v:neighbour[u]){
            if(v<=u || group[u]!=group[v] || parent[u]==v || parent[v]==u)continue;
            int x=u,y=v;
            if(ancestor(y,x))swap(x,y);
            if(ancestor(x,y)){
                int child=y;while(parent[child]!=x)child=parent[child];
                interval(child,1);interval(y,-1);
            }else{
                interval(roots[group[x]],1);interval(x,-1);interval(y,-1);
            }
        }
        entry_count.assign(roots.size(),0);
        int total=0;
        for(int t=0;t<n;t++){
            total+=delta[t];
            int u=vertices[t];allowed[u]=total==0;
            entry_count[group[u]]+=allowed[u];
        }
    }
    int pixel(int u)const{return (2*(u/cols)+1)*w+2*(u%cols)+1;}
    bool ancestor(int x,int y)const{return enter[x]<=enter[y] && enter[y]<leave[x];}
    void visit(int u,int from,int id){
        parent[u]=from;group[u]=id;enter[u]=int(vertices.size());vertices.push_back(u);
        for(int v:required[u])if(v!=from){
            if(enter[v]>=0){consistent=false;continue;}
            visit(v,u,id);
        }
        leave[u]=int(vertices.size());
    }
    bool possible()const{
        return consistent && find(entry_count.begin(),entry_count.end(),0)==entry_count.end();
    }
    bool draw(const vector<char>& partial,mt19937& gen,vector<char>& board)const{
        if(!possible())return false;
        int root=gen()%n;
        if(!allowed[root])return false;
        vector<char> visited(n),entered(roots.size());
        vector<int> stack{root};visited[root]=1;entered[group[root]]=1;
        board.assign(w*h,'#');
        for(int u=0;u<n;u++)board[pixel(u)]='.';
        int reached=1;
        while(!stack.empty()){
            int u=stack.back(),unknown=0,available[4],forced[4],count=0,must=0;
            for(int v:neighbour[u])if(v>=0 && !visited[v]){
                unknown++;char door=partial[(pixel(u)+pixel(v))/2];
                if(door=='#')continue;
                if(door!='?'){available[count++]=v;forced[must++]=v;}
                else if(!entered[group[v]] && allowed[v])available[count++]=v;
            }
            if(!unknown){stack.pop_back();continue;}
            if(!count)return false;
            int v=(must && gen()%4)?forced[gen()%must]:available[gen()%count];
            board[(pixel(u)+pixel(v))/2]='.';visited[v]=1;entered[group[v]]=1;
            reached++;stack.push_back(v);
        }
        return reached==n;
    }
};
}

extern "C" __declspec(dllexport) int depth_roots(const char* mem,int w,int h,int* out,int* report){
    vector<char> m(mem,mem+w*h);DepthForest f(m,w,h);
    fill(out,out+w*h,-1);fill(report,report+5,0);
    report[0]=f.consistent;report[1]=f.possible();
    if(!f.consistent)return 1;
    report[2]=int(f.roots.size());
    for(size_t j=0;j<f.roots.size();j++)if(f.component_size[j]>1){
        report[3]++;report[4]+=!f.entry_count[j];
    }
    for(int u=0;u<f.n;u++)out[f.pixel(u)]=f.allowed[u];
    return 1;
}
extern "C" __declspec(dllexport) int depth_draw(const char* mem,int w,int h,int count,unsigned seed,
                                                char* one,int* stats){
    vector<char> m(mem,mem+w*h),draw;DepthForest f(m,w,h);mt19937 gen(seed);
    fill(stats,stats+6,0);fill(one,one+w*h,'#');
    unordered_set<uint64_t> seen[2];
    for(int mode=0;mode<2;mode++)for(int j=0;j<count;j++){
        bool ok=mode?f.draw(m,gen,draw):completion(m,w,h,-1,gen,0,draw);
        if(!ok)continue;
        int* row=stats+mode*3;row[0]++;
        uint64_t key=1469598103934665603ULL;
        for(int i=0;i<w*h;i++){
            if(m[i]!='?' && (m[i]=='#')!=(draw[i]=='#'))return -1;
            key^=uint64_t(draw[i]=='#');key*=1099511628211ULL;
        }
        if(!seen[mode].insert(key).second)continue;
        row[1]++;
        DepthForest full(draw,w,h);
        if(full.possible()){
            row[2]++;
            if(mode && row[2]==1)copy(draw.begin(),draw.end(),one);
        }else if(mode)return -2;
    }
    return 1;
}

extern "C" __declspec(dllexport) int depth_votes(const char* mem,int w,int h,int p,int prev,int goal,
        int fd,int rd,int pf,int pr,int fuel,int health,int count,unsigned seed,double* votes,int* stats){
    fill(votes,votes+144,0.);fill(stats,stats+9,0);
    vector<char> m(mem,mem+w*h),layout;m[goal]='B';
    DepthForest f(m,w,h);if(!f.possible())return 1;
    OriginEvidence evidence(mem,w,h,p,goal,fuel,health);
    mt19937 gen(seed);unordered_set<uint64_t> seen[2];
    for(int mode=0;mode<2;mode++)for(int j=0;j<count;j++){
        bool ok=mode?f.draw(m,gen,layout):completion(m,w,h,goal,gen,0,layout);
        if(!ok)continue;
        uint64_t key=1469598103934665603ULL;
        for(int i=0;i<w*h;i++){
            if(m[i]!='?' && (m[i]=='#')!=(layout[i]=='#'))return -1;
            key^=uint64_t(layout[i]=='#');key*=1099511628211ULL;
        }
        bool novel=seen[mode].insert(key).second;
        DepthForest full(layout,w,h);bool dfs=full.possible();
        if(mode && !dfs)return -2;
        FieldReadings data(layout,w,h,evidence.site);
        bool match=data.f[p]==fd && data.r[p]==rd && (pf<0||data.f[prev]==pf) && (pr<0||data.r[prev]==pr);
        for(int arm=0;arm<3;arm++){
            if((arm==2)!=bool(mode) || (arm==1 && !dfs))continue;
            stats[arm*3]++;
            if(!novel)continue;
            stats[arm*3+1]++;
            if(!match)continue;
            stats[arm*3+2]++;
            data.add(p,fuel,health,evidence.site,votes+arm*48);
        }
    }
    return 1;
}
