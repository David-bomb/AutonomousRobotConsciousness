// Features of the first unexplored road on a route from the observed region to B.
#include "portal.cpp"
namespace {
constexpr int WIDTH=96;
struct Candidate{int p;double route;array<double,WIDTH> x{};};
struct Snapshot{
    Portal grid;vector<Candidate> candidates;
    Snapshot(const char*m,int w,int h,int pos,int goal):grid(m,w,h,goal,pos){
        auto& b=grid.b;int n=w*h;
        int shown=0,opened=0,corner=0,junctions=0;
        for(int p=0;p<n;p++){shown+=m[p]!='?';if(grid.core[p]){opened++;corner+=!(p%w%2)&&!(p/w%2);junctions+=count_if(b.edge[p].begin(),b.edge[p].end(),[](int a){return a>=0;})>=3;}}
        vector<int> exterior;
        for(int p:b.fringe)if(grid.core[p] && grid.through[0][0][p]<110)exterior.push_back(p);
        for(int p:exterior){
            int x=p%w,y=p/w,gx=goal%w,gy=goal/w;Candidate c;c.p=p;c.route=grid.through[1][0][p]*.5;
            int j=0;auto add=[&](double v){c.x[j++]=v;};
            int ox=gx-x,oy=gy-y,sx=ox<0?-1:1,sy=oy<0?-1:1;bool flip=abs(oy)>abs(ox);
            auto sample=[&](int u,int v){int X=x+(flip?v:u)*sx,Y=y+(flip?u:v)*sy;return X>=0&&Y>=0&&X<w&&Y<h?Y*w+X:-1;};
            int direct=max(abs(ox),abs(oy)),taxi=abs(ox)+abs(oy),steps=grid.through[0][0][p];
            add(w/40.);add(h/40.);add(double(shown)/n);add(double(opened)/n);add(double(corner)/max(1,opened));
            add(double(junctions)/max(1,opened));add(b.fringe.size()/150.);add(exterior.size()/75.);
            add(direct/50.);add(taxi/50.);add(steps/50.);add(c.route/50.);add((steps-direct)/25.);
            add((c.route-steps)/25.);add((taxi-c.route)/25.);add(b.forecast[0][p]/150.);add(b.gain[p]/8.);
            add(min({x,y,w-1-x,h-1-y})/20.);add(min({gx,gy,w-1-gx,h-1-gy})/20.);
            add(max(abs(ox),abs(oy))/max(1.,double(taxi)));add(x%2+y%2);add(gx%2+gy%2);
            for(int kind=0;kind<2;kind++){
                int a=1+kind*2,z=a+1;
                vector<array<double,4>> features;
                for(int t:{a,z}){
                    int site=b.sites[t];features.push_back({min(160,b.known[t][p])/100.,min(160,grid.optimistic[t][p])/100.,
                        min(180,b.forecast[0][site])/150.,double(grid.core[site])});
                }
                sort(features.begin(),features.end());
                for(auto v:features)for(double z:v)add(z);
            }
            for(int u=-2;u<=3;u++)for(int v=-2;v<=2;v++){
                int q=sample(u,v);
                add(q<0||m[q]=='#'?-1.:grid.core[q]?1.:m[q]=='?'?0.:.5);
            }
            double mass=0.;int nearer=0,close=0,neighborhood=0;
            for(int q:exterior){
                int inner=grid.through[0][0][q];nearer+=inner<steps;close+=inner<=steps+2;
                mass+=exp(-abs(inner-steps)/5.);
                neighborhood+=abs(q%w-x)+abs(q/w-y)<=5;
            }
            add(nearer/double(max(1,int(exterior.size()))));add(close/double(max(1,int(exterior.size()))));
            add(mass/40.);add(neighborhood/25.);
            for(int radius:{3,6,10}){
                int walls=0,safe=0,unknown=0,square=0;
                for(int gy2=max(0,gy-radius);gy2<min(h,gy+radius+1);gy2++)for(int gx2=max(0,gx-radius);gx2<min(w,gx+radius+1);gx2++){
                    int q=gx2+w*gy2;walls+=m[q]=='#';safe+=grid.core[q];unknown+=m[q]=='?';square++;
                }
                add(walls/double(square));add(safe/double(square));add(unknown/double(square));
            }
            for(int radius:{3,6,10}){
                int walls=0,safe=0,unknown=0,square=0;
                for(int u=1;u<=radius;u++)for(int v=-radius;v<=radius;v++){
                    int q=sample(u,v);walls+=q<0||m[q]=='#';safe+=q>=0&&grid.core[q];unknown+=q>=0&&m[q]=='?';square++;
                }
                add(walls/double(square));add(safe/double(square));add(unknown/double(square));
            }
            candidates.push_back(c);
        }
    }
};
unique_ptr<Snapshot> snapshot;
Snapshot& get(const char*m,int w,int h,int pos,int goal){
    if(!snapshot||snapshot->grid.b.map!=m||snapshot->grid.b.w!=w||snapshot->grid.b.h!=h||snapshot->grid.b.sites[0]!=goal||!snapshot->grid.core[pos])
        snapshot=make_unique<Snapshot>(m,w,h,pos,goal);
    return *snapshot;
}
}
extern "C" __declspec(dllexport) int gate_features(const char*m,int w,int h,int p,int goal,double* out,int* ids){
    auto& s=get(m,w,h,p,goal);int n=int(s.candidates.size());
    for(int i=0;i<n;i++){ids[i]=s.candidates[i].p;copy(s.candidates[i].x.begin(),s.candidates[i].x.end(),out+i*WIDTH);}
    return n;
}
extern "C" __declspec(dllexport) void training_distances(const char*m,int w,int h,int p,int goal,const char* truth,int* out){
    auto& s=get(m,w,h,p,goal);vector<int>d(w*h,faraway),queue{goal};d[goal]=0;
    for(size_t i=0;i<queue.size();i++){int u=queue[i];if(s.grid.core[u])continue;
        for(int a=0;a<8;a++){int X=u%w+dx[a],Y=u/w+dy[a],j=Y*w+X;
            if(X<=0||X>=w-1||Y<=0||Y>=h-1||truth[j]=='#'||truth[u/w*w+X]=='#'||truth[Y*w+u%w]=='#'||d[j]!=faraway)continue;
            d[j]=d[u]+1;queue.push_back(j);}
    }
    for(size_t i=0;i<s.candidates.size();i++)out[i]=d[s.candidates[i].p];
}
extern "C" __declspec(dllexport) int training_window(const char* truth,int w,int h,int start,int chosen,int radius,int both,char* out){
    int n=w*h;vector<array<int,8>> edge(n);
    for(int p=0;p<n;p++){out[p]=(truth[p]=='F'||truth[p]=='R')?truth[p]:'?';edge[p].fill(-1);
        if(truth[p]=='#')continue;
        for(int a=0;a<8;a++){int X=p%w+dx[a],Y=p/w+dy[a],q=Y*w+X;
            if(X>0&&X<w-1&&Y>0&&Y<h-1&&truth[q]!='#'&&truth[p/w*w+X]!='#'&&truth[Y*w+p%w]!='#')edge[p][a]=q;
        }
    }
    auto breadth=[&](int src,vector<int>& parent){
        vector<int>d(n,faraway),q{src};parent.assign(n,-1);d[src]=0;
        for(size_t i=0;i<q.size();i++)for(int v:edge[q[i]])if(v>=0&&d[v]==faraway){
            d[v]=d[q[i]]+1;parent[v]=q[i];q.push_back(v);
        }
        return d;
    };
    auto reveal=[&](int p){for(int Y=p/w-1;Y<=p/w+1;Y++)for(int X=p%w-1;X<=p%w+1;X++){
        int q=Y*w+X;out[q]=truth[q]=='A'?'.':truth[q];}};
    vector<int> parent;auto ds=breadth(start,parent);vector<int>fs,rs;
    for(int p=0;p<n;p++){if(truth[p]=='F')fs.push_back(p);if(truth[p]=='R')rs.push_back(p);}
    sort(fs.begin(),fs.end(),[&](int a,int b){return ds[a]<ds[b];});int center=fs[chosen%2];
    for(int p=center;p>=0;p=parent[p])reveal(p);
    ds=breadth(center,parent);for(int p=0;p<n;p++)if(ds[p]<=radius)reveal(p);
    if(both){int repair=*min_element(rs.begin(),rs.end(),[&](int a,int b){return ds[a]<ds[b];});
        for(int p=repair;p>=0;p=parent[p])reveal(p);}
    return center;
}
extern "C" __declspec(dllexport) void gate_actions(const char*m,int w,int h,int pos,int goal,int fuel,int health,const double* prob,double* out,double* confidence){
    auto& s=get(m,w,h,pos,goal);auto& b=s.grid.b;Field road,first;b.from(pos,road,first);
    vector<Stop> options{{-1,0,fuel,2*health-1,0}};array<vector<Stop>,5> admitted;
    for(size_t i=0;i<options.size();i++){auto t=options[i];auto& ds=t.index<0?road:b.known[t.index];
        for(int j=1;j<5;j++){int p=b.sites[j],d=ds[p];if(!d||d>min(t.fuel,t.health))continue;
            Stop a{j,t.time+d,j<3?100:t.fuel-d,j<3?t.health-d:199,t.index<0?first[p]:t.first};
            if(min(a.health,a.fuel)<=0||any_of(admitted[j].begin(),admitted[j].end(),[&](auto z){return dominates(z,a);}))continue;
            auto& q=admitted[j];q.erase(remove_if(q.begin(),q.end(),[&](auto z){return dominates(a,z);}),q.end());q.push_back(a);options.push_back(a);
        }
    }
    array<Best,12> best;
    for(auto t:options){
        auto& ds=t.index<0?road:b.known[t.index];
        for(size_t k=0;k<s.candidates.size();k++){
            auto& g=s.candidates[k];int p=g.p,d=ds[p],m=t.index<0?first[p]:t.first,stock=min(t.fuel,t.health)-d;
            int lower=s.grid.through[0][0][p];if(!m||stock<lower)continue;
            auto y=prob+6*k;
            for(int j=0;j<3;j++){
                double budget=clamp((stock-2.)*(1.-j*.14),0.,99.);
                static const int cutoff[]={0,15,30,45,60,80,100};
                int bucket=0;while(bucket<5&&budget>cutoff[bucket+1])bucket++;
                double part=(budget-cutoff[bucket])/(cutoff[bucket+1]-cutoff[bucket]);
                double pr=(bucket?y[bucket-1]:0.)*(1-part)+y[bucket]*part;
                for(int kind=0;kind<4;kind++){
                    double merit=log(max(pr,1.e-6))-(d+t.time)/(kind==1?55.:kind==2?170.:700.);
                    if(kind==2)merit-=g.route/50.;
                    if(kind==3)merit-=g.route/15.;
                    best[kind*3+j].offer(-merit,m);
                }
            }
        }
    }
    for(int a=0;a<8;a++)for(int j=0;j<12;j++)out[a*12+j]=(best[j].mask>>a)&1;
    for(int j=0;j<12;j++)confidence[j]=exp(-max(0.,best[j].value));
}
