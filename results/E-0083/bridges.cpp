#include "../E-0027/rooms.cpp"
#include <map>
#include <random>
#include <stdexcept>

namespace bridges83 {
using Engine=std::mt19937;
int pick(Engine& rng,int n){return std::uniform_int_distribution<int>(0,n-1)(rng);}
double uniform(Engine& rng){return std::generate_canonical<double,32>(rng);}

// Bit 0 allows a closed door; bits 1 and 2 allow the two elbows.
struct Edge{int a,b,allow=7;std::array<Vec,2> path;};
struct Sample{Bits choice;Bits tree;double logweight=0;};
Sample draw(int n,const std::vector<Edge>& links,double prob,Engine& rng){
    Vec order(links.size());std::iota(order.begin(),order.end(),0);
    std::shuffle(order.begin(),order.end(),rng);
    DSU components(n);Sample s;s.choice.resize(links.size());s.tree.resize(links.size());
    for(int e:order)s.tree[e]=components.join(links[e].a,links[e].b);
    for(size_t e=0;e<links.size();++e){
        double open=s.tree[e]?1.:prob;
        const int allow=links[e].allow;
        double a=(allow&1)?1-open:0,b=(allow&2)?open*.5:0,c=(allow&4)?open*.5:0;
        double z=a+b+c;
        if(!z){s.logweight=-INFINITY;return s;}
        s.logweight+=std::log(z);
        double value=uniform(rng)*z;
        s.choice[e]=value<a?0:value<a+b?1:2;
    }
    return s;
}

bool room(const Snapshot& g,const Layout& a,int i,int j,Engine& rng,Bits& base,int& center){
    Box b=box(g,a,i,j);double best=-1.;Vec bestcells;
    for(int trial=0;trial<48;++trial){
        int x=(b.l+b.r)/2+pick(rng,2),y=(b.t+b.b)/2+pick(rng,2);
        int rx=1+pick(rng,std::max(1,(b.r-b.l)/2-1)),ry=1+pick(rng,std::max(1,(b.b-b.t)/2-1));
        int left=b.l+pick(rng,2),top=b.t+pick(rng,2);
        int right=b.r-1-pick(rng,2),bottom=b.b-1-pick(rng,2);
        int hi=pick(rng,2),lo=pick(rng,2);
        Vec cells;double score=2.*uniform(rng);bool fits=true;
        for(int yy=b.t;yy<=b.b&&fits;++yy)for(int xx=b.l;xx<=b.r;++xx){
            int trim=yy==top?hi:yy==bottom?lo:0;
            double vx=double(xx-x)/rx,vy=double(yy-y)/ry;
            bool on=a.island?vx*vx+vy*vy<=1.03:
                yy>=top&&yy<=std::max(bottom,y)&&xx>=std::min(x,left+trim)&&xx<=std::max(x,right-trim);
            if(!on)continue;
            int q=site(g,a,xx,yy);
            if(!g.possible[q]){fits=false;break;}
            cells.push_back(q);score+=g.memory[q]!='?';
        }
        if(fits&&score>best){best=score;bestcells=std::move(cells);center=site(g,a,x,y);}
    }
    if(best<0)return false;
    for(int q:bestcells)base[q]=1;
    return true;
}

Vec elbow(int p,int t,int stride,bool vertical){
    Vec path{p};
    for(int k=0;k<2;++k,vertical=!vertical){
        int diff=vertical?t/stride-p/stride:t%stride-p%stride;
        int step=(diff>0?1:-1)*(vertical?stride:1);
        for(int i=0;i<std::abs(diff);++i){p+=step;path.push_back(p);}
    }
    return path;
}

bool assign(const Snapshot& g,const Bits& base,std::vector<Edge>& links,Engine& rng){
    using Cover=std::vector<std::pair<int,int>>;
    std::vector<Cover> cover(g.n);
    for(int i=0;i<int(links.size());++i){
        auto& e=links[i];
        for(int k=0;k<2;++k){
            const auto& path=e.path[k];
            if(std::any_of(path.begin(),path.end(),[&](int p){return !g.possible[p];})){
                e.allow&=~(2<<k);continue;
            }
            for(int p:path){
                if(base[p]||g.memory[p]=='?')continue;
                auto& at=cover[p];
                if(at.empty()||at.back().first!=i)at.emplace_back(i,0);
                at.back().second|=2<<k;
            }
        }
    }
    Vec required;
    for(int p:g.known)if(g.possible[p]&&!base[p]){
        if(cover[p].empty())return false;
        required.push_back(p);
    }
    std::stable_sort(required.begin(),required.end(),[&](int p,int q){return cover[p].size()<cover[q].size();});
    for(int p:required){
        Cover candidates;bool implied=false;
        for(auto item:cover[p]){
            int allowed=links[item.first].allow,common=allowed&item.second;
            if(common==allowed){implied=true;break;}
            if(common)candidates.emplace_back(item.first,common);
        }
        if(implied)continue;
        if(candidates.empty())return false;
        auto choice=candidates[pick(rng,int(candidates.size()))];
        links[choice.first].allow=choice.second;
    }
    return true;
}

std::vector<Bits> resample(const std::vector<Sample>& s,Engine& rng,double& ess,int& positive){
    double high=-INFINITY;
    for(const auto& v:s)high=std::max(high,v.logweight);
    if(!std::isfinite(high))return {};
    std::vector<double> cdf;double sum=0,squares=0;
    for(const auto& v:s){double w=std::exp(v.logweight-high);sum+=w;squares+=w*w;positive+=w>0;cdf.push_back(sum);}
    ess=sum*sum/squares;std::vector<Bits> out;
    double offset=uniform(rng);size_t index=0;
    for(int i=0;i<8;++i){
        double u=(i+offset)*sum/8.;
        while(index+1<s.size()&&cdf[index]<=u)++index;
        out.push_back(s[index].choice);
    }
    return out;
}

std::vector<Bits> permute(const std::vector<Bits>& joint,Engine& rng,int& errors){
    auto marginal=joint;
    for(size_t e=0;e<joint[0].size();++e){
        Vec col;int counts[3]={};
        for(auto& row:joint){col.push_back(row[e]);++counts[row[e]];}
        std::shuffle(col.begin(),col.end(),rng);
        for(size_t i=0;i<col.size();++i){marginal[i][e]=col[i];--counts[col[i]];}
        for(int k:counts)errors+=std::abs(k);
    }
    return marginal;
}

// out[0:32] raster votes, channels J,M with both sensors, then J,M before sensors.
// Remaining counters are labelled in policy_impl.py.
void evaluate(const Snapshot& g,int target,const Bits& base,const std::vector<Edge>& edges,
              int n,const std::vector<Bits>& rows,int arm,std::map<Bits,int>& multiplicity,double* out){
    for(const auto& state:rows){
        Bits raster=base;DSU components(n);int joins=0;
        for(size_t i=0;i<edges.size();++i)if(state[i]){
            const auto& e=edges[i];joins+=components.join(e.a,e.b);
            for(int q:e.path[state[i]-1])raster[q]=1;
        }
        ++multiplicity[raster];
        if(joins!=n-1)++out[38+arm];
        bool conflict=std::any_of(g.known.begin(),g.known.end(),[&](int p){return raster[p]!=g.possible[p];});
        if(conflict){++out[36];continue;}
        Vec d;Bits first;g.wave(raster,{g.p},-1,d,&first);
        bool match=true;
        for(int k=1;k<=2;++k){
            int nearest=inf;for(int z:g.sites[k])nearest=std::min(nearest,d[z]);
            bool same=(nearest==inf?-1:nearest)==g.measured[k];
            if(same)++out[50+2*arm+k-1];
            match&=same;
        }
        if(match)++out[42+arm];
        if(d[target]==inf||!first[target]){++out[40+arm];continue;}
        int count=0;for(int a=0;a<8;++a)count+=(first[target]>>a)&1;
        double vote=1./(32.*count);
        for(int a=0;a<8;++a)if(first[target]&(1<<a)){
            out[(2+arm)*8+a]+=vote;
            if(match)out[arm*8+a]+=vote;
        }
    }
}

void predict(const Snapshot& g,int target,double pisland,double* out){
    auto layouts=partitions(g,pisland);std::map<Bits,int> raster_mass[2];
    for(int slot=0;slot<std::min(4,int(layouts.size()));++slot){
        auto& a=layouts[slot];int n=a.cols*a.rows;if(n>64){++out[54];continue;}
        Engine rng(8301u+10103u*slot);Bits base(g.n,0);Vec centers(n);bool good=true;
        for(int i=0;i<n;++i)if(!room(g,a,i%a.cols,i/a.cols,rng,base,centers[i])){good=false;break;}
        if(!good){++out[55];continue;}
        std::vector<Edge> edges;
        for(int i=0;i<n;++i)for(int j:{(i%a.cols<a.cols-1?i+1:-1),i+a.cols}){
            if(j<0||j>=n)continue;
            Edge e;e.a=i;e.b=j;
            for(int k=0;k<2;++k)e.path[k]=elbow(centers[i],centers[j],g.s,bool(k));
            edges.push_back(std::move(e));
        }
        if(!assign(g,base,edges,rng)){++out[56];continue;}
        std::vector<Sample> samples;
        for(int i=0;i<48;++i)samples.push_back(draw(n,edges,a.island?.15:.30,rng));
        int positive=0;double ess=0;auto joint=resample(samples,rng,ess,positive);
        if(joint.empty()){++out[57];continue;}
        ++out[32];out[33]+=positive;out[34]+=ess;int errors=0;
        auto marginal=permute(joint,rng,errors);out[35]+=errors;
        evaluate(g,target,base,edges,n,joint,0,raster_mass[0],out);
        evaluate(g,target,base,edges,n,marginal,1,raster_mass[1],out);
    }
    for(int arm=0;arm<2;++arm){
        int total=0,squares=0,largest=0;
        for(const auto& info:raster_mass[arm]){total+=info.second;squares+=info.second*info.second;largest=std::max(largest,info.second);}
        out[44+arm]=double(raster_mass[arm].size());
        out[46+arm]=double(largest)/32.;
        out[48+arm]=squares?double(total*total)/squares:0.;
    }
}
}
extern "C" __declspec(dllexport) void bridge_predict(const char* m,int w,int h,int x,int y,int bx,int by,int tx,int ty,int fuel,int repair,double pi,double* out){
    std::fill(out,out+58,0.);
    if(w<6||h<6||int64_t(w)*h>4096||(tx==x&&ty==y))return;
    Snapshot g(m,w,h,x,y,bx,by,fuel,repair);
    bridges83::predict(g,g.id(tx,ty),pi,out);
}
extern "C" __declspec(dllexport) void bridge_toy(int n,int m,const int* ends,const int* allow,double prob,int count,double* result){
    using namespace bridges83;
    int size=1<<m;std::fill(result,result+2*size+3*m+1,0.);
    std::vector<Edge> edges(m);
    for(int i=0;i<m;++i){edges[i].a=ends[2*i];edges[i].b=ends[2*i+1];edges[i].allow=allow[i];}
    Engine rng(8301);
    for(int i=0;i<count;++i){
        Sample s=draw(n,edges,prob,rng);
        double wt=std::exp(s.logweight);if(!wt)continue;
        int tree=0,doors=0;
        for(int e=0;e<m;++e){
            tree|=int(s.tree[e])<<e;doors|=int(s.choice[e]!=0)<<e;
            result[2*size+3*e+s.choice[e]]+=wt;
        }
        result[tree]+=wt;result[size+doors]+=wt;result[2*size+3*m]+=wt;
    }
}
extern "C" __declspec(dllexport) void bridge_fixture(int* out){
    using namespace bridges83;
    std::fill(out,out+7,0);
    std::string memory(49,'?');memory[8]='.';memory[40]='B';
    Snapshot g(memory.data(),7,7,1,1,5,5,-1,-1);
    Bits room(g.n,0);Vec centers{g.id(1,1),g.id(5,1),g.id(1,5),g.id(5,5)};
    std::vector<Edge> edges;
    for(auto ab:std::array<std::pair<int,int>,4>{{{0,1},{0,2},{1,3},{2,3}}}){
        Edge e;e.a=ab.first;e.b=ab.second;
        for(int k=0;k<2;++k)e.path[k]=elbow(centers[e.a],centers[e.b],g.s,bool(k));
        if(e.path[0]==e.path[1])++out[0];
        edges.push_back(e);
    }
    for(int q:centers)room[q]=1;
    std::vector<Bits> joint;
    for(int i=0;i<8;++i){Bits row(4,1);row[i%4]=0;joint.push_back(row);}
    for(int rep=0;rep<100&&!out[2];++rep){
        Engine rng(101+rep);int errors=0;auto m=permute(joint,rng,errors);
        double diag[58]={};std::map<Bits,int> counts;
        evaluate(g,centers[3],room,edges,4,m,1,counts,diag);
        out[1]+=errors;out[2]=int(diag[39]);out[3]=int(diag[41]);
        if(!out[3])out[2]=0;
    }
    Bits r(g.n,0);int p=g.p;r[p]=r[p+1+g.s]=1;
    out[4]=!g.edge(r,p,5);r[p+1]=r[p+g.s]=1;out[4]+=g.edge(r,p,5);
    for(auto& e:edges)for(int q:e.path[0])room[q]=1;
    double d[58]={};std::map<Bits,int> counts;evaluate(g,centers[3],room,edges,4,joint,0,counts,d);
    out[5]=int(counts.size());
    std::vector<Bits> same(8,Bits(4,1));Engine rng(1);int err=0;out[6]=permute(same,rng,err)==same&&!err;
}
