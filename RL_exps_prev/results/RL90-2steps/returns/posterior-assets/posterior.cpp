// Train-path-conditioned latent mazes. The only runtime map passed here is the observed type memory.
#include "joint_paths.cpp"
#include <unordered_map>
namespace {
using Layout=vector<array<int,8>>;
struct Sets {
    vector<int> parent;
    Sets(int n):parent(n,-1){}
    int root(int i){while(parent[i]>=0){if(parent[parent[i]]>=0)parent[i]=parent[parent[i]];i=parent[i];}return i;}
    bool join(int i,int j){i=root(i);j=root(j);if(i==j)return false;
        if(parent[i]>parent[j])swap(i,j);parent[i]+=parent[j];parent[j]=i;return true;}
};
struct Link {int p,a,b;};
bool completion(const vector<char>& partial,int w,int h,int goal,mt19937& rng,int style,vector<char>& m){
    m=partial;const int n=w*h;Sets groups(n);vector<Link> links;
    for(int y=1;y<h-1;++y)for(int x=1;x<w-1;++x){
        int p=y*w+x;
        if((x&1)&&(y&1)){if(m[p]=='#')return false;m[p]='.';}
        else if((x&1)!=(y&1)){
            int offset=(x&1)?w:1;
            if(m[p]=='#')continue;
            Link edge{p,p-offset,p+offset};
            if(m[p]!='?'||p==goal)groups.join(edge.a,edge.b);
            else links.push_back(edge);
        }
    }
    vector<vector<pair<int,int>>> graph(n);
    for(auto edge:links){
        int i=groups.root(edge.a),j=groups.root(edge.b);
        if(i!=j){graph[i].push_back({j,edge.p});graph[j].push_back({i,edge.p});}
    }
    vector<int> nodes;
    for(int y=1;y<h-1;y+=2)for(int x=1;x<w-1;x+=2)nodes.push_back(groups.root(y*w+x));
    vector<int> stack{nodes[rng()%nodes.size()]};vector<char> visited(n);visited[stack[0]]=1;
    while(!stack.empty()){
        int index=style%3==1?int(rng()%stack.size()):int(stack.size())-1;
        int u=stack[index];int choices=0,selected=-1,opening=-1;
        for(auto pair:graph[u])if(!visited[pair.first]&&rng()%++choices==0){
            selected=pair.first;opening=pair.second;
        }
        if(selected<0){stack[index]=stack.back();stack.pop_back();continue;}
        m[opening]='.';visited[selected]=1;stack.push_back(selected);
    }
    for(int node:nodes)if(!visited[node])return false;
    for(auto e:links)if(m[e.p]=='?'&&style==2&&rng()%100<12)m[e.p]='.';
    for(int y=0;y<h;++y)for(int x=0;x<w;++x){
        int u=y*w+x;if(m[u]!='?')continue;
        if(u==goal)m[u]='.';
        else if(style==2&&x>0&&y>0&&x<w-1&&y<h-1&&!(x&1)&&!(y&1)&&
             ((m[u-1]=='.'&&m[u+1]=='.')||(m[u-w]=='.'&&m[u+w]=='.'))&&rng()%100<9)m[u]='.';
        else m[u]='#';
    }
    return true;
}
struct Latent{
    array<vector<int>,5> d;
    array<array<int,4>,3> need;
    array<int,5> site;
    Layout legal;
    double weight;
    int nearest(int k,int p)const{return min(d[2*k][p],d[2*k+1][p]);}
    void thresholds(){
        for(int g=0;g<3;++g){int extra=g==0?0:g==1?3:8;auto& v=need[g];v.fill(inf);
            for(int i=0;i<4;++i){
                int direct=d[4][site[i]]+extra;
                if(direct<=(i<2?100:199))v[i]=direct;
                for(int j=0;j<4;++j)if((i<2)!=(j<2)&&d[j][site[i]]+extra<=50)
                    v[i]=min(v[i],d[j][site[i]]+extra+1);
            }
            for(int iteration=0;iteration<5;++iteration)for(int i=0;i<4;++i)for(int j=0;j<4;++j){
                if(i==j)continue;
                int leg=d[j][site[i]]+extra;bool same=(i<2)==(j<2);
                if(leg>(i<2?100:199)||(!same&&(i<2?100:199)-leg<v[j]))continue;
                v[i]=min(v[i],leg+(same?v[j]:1));
            }
        }
    }
    bool viable(int p,int fuel,int hp,int g)const{
        if(p==site[4])return true;
        if(min(fuel,hp)<=0)return false;
        int e=g==0?0:g==1?3:8;
        if(d[4][p]+e<=min(fuel,hp))return true;
        for(int i=0;i<4;++i){
            int leg=d[i][p]+e;
            if(leg<=(i<2?fuel:hp)&&(i<2?hp:fuel)-leg>=max(1,need[g][i]))return true;
        }
        return false;
    }
    void step(int p,int& f,int& h)const{
        --f;--h;
        if(p==site[0]||p==site[1])f=100;
        if(p==site[2]||p==site[3])h=199;
    }
};
}
extern "C" __declspec(dllexport) void posterior(const char* grid,int w,int h,int pos,int previous,const int* sites,
    const int* now,const int* old,int fuel,int health,int attempts,double* out){
    using namespace std;
    constexpr int cols=16;fill(out,out+8*cols,0.);
    Board board(grid,w,h);vector<int> first;
    auto from=board.dist(pos,&first),before=board.dist(previous);
    array<vector<Witness>,2> samples;array<vector<double>,2> cumulative;
    for(int s=0;s<2;++s){
        auto to=board.dist(sites[2*s]),other=board.dist(sites[2*s+1]);
        for(size_t u=0;u<to.size();++u)to[u]=min(to[u],other[u]);
        samples[s]=witnesses(board,pos,previous,s,sites,now,old,from,before,first,to);
        double sum=0.;for(auto& item:samples[s]){sum+=item.mass;cumulative[s].push_back(sum);}
    }
    mt19937 random(113271);vector<Latent> worlds;
    double peak=-1.e9;
    for(int trial=0;trial<attempts;++trial){
        vector<char> forced(grid,grid+w*h),complete;
        for(int s=0;s<2;++s)if(!samples[s].empty()){
            double q=generate_canonical<double,32>(random)*cumulative[s].back();
            int id=int(lower_bound(cumulative[s].begin(),cumulative[s].end(),q)-cumulative[s].begin());
            reveal(forced,w,samples[s][id]);
        }
        if(!completion(forced,w,h,sites[4],random,trial%4,complete))continue;
        Board fake(complete.data(),w,h);
        Latent world;
        for(int j=0;j<5;++j){world.site[j]=sites[j];world.d[j]=fake.dist(sites[j]);}
        double err=0.;
        for(int s=0;s<2;++s){
            int cur=world.nearest(s,pos),delta=world.nearest(s,previous)-cur;
            err+=(s==0?.68:.55)*abs(cur-now[s]);
            if(old[s]>=0)err+=2.8*abs(delta-(old[s]-now[s]));
        }
        world.weight=-err;peak=max(peak,-err);world.thresholds();world.legal=move(fake.known);
        worlds.push_back(move(world));
    }
    if(worlds.empty())return;
    double total=0.;array<unordered_map<int,array<double,8>>,8> contingent;
    for(auto& z:worlds){
        double mass=exp(z.weight-peak);total+=mass;
        int f0=z.nearest(0,pos),r0=z.nearest(1,pos);
        for(int a=0;a<8;++a){
            int q=z.legal[pos][a];if(q<0)continue;
            int f=fuel,hp=2*health-1;z.step(q,f,hp);
            double* v=out+a*cols;
            v[0]+=mass*(z.nearest(0,q)<f0);v[1]+=mass*(z.nearest(1,q)<r0);
            v[2]+=mass*(z.d[4][q]<z.d[4][pos]);
            for(int g=0;g<3;++g)v[3+g]+=mass*z.viable(q,f,hp,g);
            for(int s=0;s<2;++s){
                int nearest=z.d[2*s][q]<=z.d[2*s+1][q]?2*s:2*s+1;
                int walk=z.d[nearest][q];
                int margin=min((s==0?f:hp)-walk,(s==0?hp:f)-walk-z.need[0][nearest]);
                v[6+s]+=mass*clamp((margin+5.)/12.,0.,1.);
                v[8+s]+=mass*(margin>=0&&z.nearest(s,q)<z.nearest(s,pos));
            }
            int roads=0;for(int b=0;b<8;++b)if(z.legal[q][b]>=0)roads|=1<<b;
            int signature=roads+256*((z.nearest(0,q)-f0+1)+3*(z.nearest(1,q)-r0+1));
            auto& future=contingent[a][signature];
            for(int b=0;b<8;++b){
                int next=z.legal[q][b];if(next<0)continue;
                int f2=f,h2=hp;z.step(next,f2,h2);
                double useful=0.;
                if(q==sites[4])useful=1.;
                else if(min(f,hp)>0)
                    useful=.68*z.viable(next,f2,h2,0)+.18*z.viable(next,f2,h2,1)+.14*z.viable(next,f2,h2,2);
                future[b]+=mass*useful;
            }
        }
    }
    for(int a=0;a<8;++a){
        double* v=out+a*cols;
        for(auto& e:contingent[a])v[10]+=*max_element(e.second.begin(),e.second.end());
        for(int j=0;j<=10;++j)v[j]/=total;
        v[11]=exp(max(-30.,peak));v[12]=total/worlds.size();
        v[13]=log1p(double(contingent[a].size()))/5.;
        for(int k=0;k<2;++k)v[14+k]=log1p(double(samples[k].size()))/10.;
    }
}
