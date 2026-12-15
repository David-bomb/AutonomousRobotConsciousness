// Rate the first unobserved leg, forbidding forecasts that turn back into
// already surveyed roads before they reach B or an outlying service.
#include "survey-v2.cpp"
namespace {
struct Portal{
    Board b;Field core;array<array<Field,5>,2> through;array<Field,5> optimistic;
    Portal(const char* m,int w,int h,int goal,int pos):b(m,w,h,goal){
        Field dist,mask;b.from(pos,dist,mask);core.resize(w*h);
        for(int u=0;u<w*h;u++)core[u]=dist[u]<faraway;
        array<Graph,2> exterior{Graph(w*h),Graph(w*h)};Graph any(w*h);
        for(int y=1;y<h-1;y++)for(int x=1;x<w-1;x++){
            int u=y*w+x;if(m[u]=='#')continue;
            for(int a=0;a<8;a++){
                int X=x+dx[a],Y=y+dy[a],v=Y*w+X,i=y*w+X,j=Y*w+x;
                if(X<=0||X>=w-1||Y<=0||Y>=h-1||m[v]=='#'||m[i]=='#'||m[j]=='#')continue;
                any[u].emplace_back(v,1);
                if(core[u])continue;
                exterior[0][u].emplace_back(v,1);
                // Unknown corner-cutting through a room is less common than a corridor.
                int weight=2+(a>=4?3:0)+((X%2==0)&&(Y%2==0)?2:0);
                exterior[1][u].emplace_back(v,weight);
            }
        }
        for(int t=0;t<5;t++){
            optimistic[t]=field(any,b.sites[t]);
            for(int z=0;z<2;z++)through[z][t]=field(exterior[z],b.sites[t]);
        }
    }
};
}
extern "C" __declspec(dllexport) void portals(const char* m,int w,int h,int pos,int goal,int fuel,int health,
    double* feat,int* bounds){
    static unique_ptr<Portal> board;
    if(!board||board->b.map!=m||board->b.w!=w||board->b.h!=h||board->b.sites[0]!=goal||!board->core[pos])
        board=make_unique<Portal>(m,w,h,goal,pos);
    const auto& p=*board;const auto& b=p.b;Field dist,first;b.from(pos,dist,first);
    bounds[0]=p.optimistic[0][pos];bounds[1]=b.known[0][pos];
    bounds[2]=min(b.known[1][pos],b.known[2][pos]);bounds[3]=min(b.known[3][pos],b.known[4][pos]);
    vector<Stop> opts{{-1,0,fuel,2*health-1,0}};array<vector<Stop>,5> accepted;
    for(size_t i=0;i<opts.size();i++){
        auto s=opts[i];auto& road=s.index<0?dist:b.known[s.index];
        for(int j=1;j<5;j++){
            int v=b.sites[j],d=road[v];
            if(!d||d>min(s.fuel,s.health))continue;
            Stop t{j,s.time+d,j<=2?100:s.fuel-d,j>=3?199:s.health-d,s.index<0?first[v]:s.first};
            if(min(t.fuel,t.health)<=0)continue;
            if(any_of(accepted[j].begin(),accepted[j].end(),[&](auto a){return dominates(a,t);}))continue;
            accepted[j].erase(remove_if(accepted[j].begin(),accepted[j].end(),[&](auto a){return dominates(t,a);}),accepted[j].end());
            opts.push_back(t);accepted[j].push_back(t);
        }
    }
    array<Best,20> best;
    for(auto s:opts){
        auto& road=s.index<0?dist:b.known[s.index];
        for(int q:b.fringe){
            int d=road[q],mask=s.index<0?first[q]:s.first,f=s.fuel-d,hp=s.health-d,t=s.time+d;
            if(!mask||min(f,hp)<=0)continue;
            for(int target=0;target<5;target++){
                int a=p.through[0][target][q],z=p.through[1][target][q];
                if(a>=faraway||z>=faraway)continue;
                double outer=z*.5,tail=target?b.forecast[0][b.sites[target]]*.5:0.;
                int kind=target==0?0:target<=2?1:2;
                for(int k=0;k<5;k++){
                    double factor=1.+.5*k,leg=outer*factor;
                    double fh=kind==1?min(100.,hp-leg):kind==2?min(double(f)-leg,199.):min(f,hp)-leg;
                    double miss=max(0.,leg-min(f,hp))+(kind?max(0.,tail-fh):0.);
                    double novelty=.055*b.gain[q];
                    double path=leg+tail,penalty=8.*miss;
                    best[k].offer(.03*t+path+penalty-novelty,mask);
                    best[5+k].offer(.32*t+path+penalty-novelty,mask);
                    best[10+k].offer(.05*t+path+penalty-.15*min(100.,min(f,hp)-leg)-novelty,mask);
                    best[15+k].offer(.02*t+.2*path+penalty-.8*min(100.,min(f,hp)-leg)-novelty,mask);
                }
            }
        }
    }
    for(int a=0;a<8;a++)for(int j=0;j<20;j++)feat[a*20+j]=(best[j].mask>>a)&1;
}
