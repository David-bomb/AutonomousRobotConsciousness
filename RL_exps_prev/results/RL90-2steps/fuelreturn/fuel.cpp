// Action features use the current cell memory, current resource readings and goal position.
#include "portal.cpp"
namespace {
struct Forecast{double value=1.e20;int mask=0,remaining=-10000;
    void offer(double p,int m,int slack){
        if(!m)return;
        if(p<value-1.e-7){value=p;mask=m;remaining=slack;}
        else if(abs(value-p)<1.e-7){mask|=m;remaining=max(remaining,slack);}
    }
};
}
extern "C" __declspec(dllexport) void fuels(const char* memory,int w,int h,int pos,int goal,
    int fuel,int health,int read_f,int read_r,double* out,int* info){
    static unique_ptr<Portal> cache;
    if(!cache||cache->b.map!=memory||cache->b.w!=w||cache->b.h!=h||cache->b.sites[0]!=goal||!cache->core[pos])
        cache=make_unique<Portal>(memory,w,h,goal,pos);
    auto& surface=*cache;auto& b=surface.b;Field road,first;b.from(pos,road,first);
    int hp=2*health-1;
    info[0]=b.known[0][pos];info[1]=surface.optimistic[0][pos];info[2]=b.forecast[0][pos];
    info[3]=min(b.known[1][pos],b.known[2][pos]);info[4]=min(b.known[3][pos],b.known[4][pos]);
    info[5]=0;info[6]=faraway;info[7]=faraway;
    for(int i=1;i<3;i++)for(int j=3;j<5;j++){
        int d=b.known[i][b.sites[j]];info[5]|=d<=50;
        if(b.known[i][pos]==info[3])info[6]=min(info[6],d);
    }
    int bestF=faraway,viaR=faraway;
    for(int i=1;i<3;i++){
        bestF=min(bestF,b.known[i][pos]);
        for(int j=3;j<5;j++)if(b.known[j][pos]<=hp)
            viaR=min(viaR,b.known[j][pos]+b.known[i][b.sites[j]]);
    }
    info[7]=viaR;
    vector<Stop> opts{{-1,0,fuel,hp,0}};array<vector<Stop>,5> admitted;
    for(size_t u=0;u<opts.size();u++){
        auto s=opts[u];auto& D=s.index<0?road:b.known[s.index];
        for(int i=1;i<5;i++){
            int to=b.sites[i],d=D[to];
            if(!d||d>min(s.fuel,s.health))continue;
            Stop dest{i,s.time+d,i<=2?100:s.fuel-d,i>=3?199:s.health-d,s.index<0?first[to]:s.first};
            if(min(dest.fuel,dest.health)<=0||any_of(admitted[i].begin(),admitted[i].end(),[&](auto a){return dominates(a,dest);}))continue;
            admitted[i].erase(remove_if(admitted[i].begin(),admitted[i].end(),[&](auto a){return dominates(dest,a);}),admitted[i].end());
            admitted[i].push_back(dest);opts.push_back(dest);
        }
    }
    array<Forecast,16> cand;
    info[24]=0;
    for(auto s:opts){
        auto& D=s.index<0?road:b.known[s.index];
        if(D[goal]<=min(s.fuel,s.health))info[24]=1;
    }
    if(b.known[0][pos]>min(fuel,hp))for(auto s:opts){
        auto& D=s.index<0?road:b.known[s.index];
        for(int p:b.fringe){
            int d=D[p],f=s.fuel-d,hleft=s.health-d,m=s.index<0?first[p]:s.first,t=s.time+d;
            if(!m||min(f,hleft)<1)continue;
            double route=surface.through[1][0][p]*.5;
            // A finite leg through newly revealed roads must continue outside the surveyed component.
            if(route>=faraway*.5)continue;
            double gain=.08*b.gain[p];
            for(int k=0;k<4;k++){
                double tail=route*(1.+k*.55),deficit=max(0.,tail-min(f,hleft));
                int sl=int(min(f,hleft)-tail);
                cand[k].offer(t+tail+6*deficit-gain,m,sl);
                cand[k+4].offer(.04*t+tail+6*deficit-.20*min(f,hleft)-gain,m,sl);
                bool can_return=false;
                for(int j=1;j<3;j++){
                    int back=b.known[j][p],rf=hleft-back;
                    int known_r=min(b.known[3][b.sites[j]],b.known[4][b.sites[j]]);
                    int upper_r=min(known_r,b.known[j][pos]+read_r);
                    double next_goal=b.forecast[0][b.sites[j]]*.70;
                    if(back<=f && rf>=min(double(upper_r),next_goal)+3)can_return=true;
                }
                if(can_return)cand[k+8].offer(t+tail+2*deficit-gain,m,sl);
                if(sl>=3)cand[k+12].offer(t+tail-gain,m,sl);
            }
        }
    }
    for(int k=0;k<16;k++)info[8+k]=cand[k].remaining;
    for(int a=0;a<8;a++){
        int q=b.edge[pos][a];double* f=out+a*28;
        if(q<0)continue;
        f[0]=1.;
        int kf=min(b.known[1][q],b.known[2][q]),kr=min(b.known[3][q],b.known[4][q]);
        int loF=min(surface.optimistic[1][q],surface.optimistic[2][q]),loR=min(surface.optimistic[3][q],surface.optimistic[4][q]);
        f[1]=kf==bestF-1;f[2]=kr==info[4]-1;
        f[3]=kf<=read_f-1;f[4]=kr<=read_r-1;f[5]=loF<=read_f-1;f[6]=loR<=read_r-1;
        f[7]=b.known[0][q]==b.known[0][pos]-1;f[8]=surface.optimistic[0][q]==info[1]-1;
        int via=faraway;
        for(int j=3;j<5;j++)for(int i=1;i<3;i++)via=min(via,b.known[j][q]+b.known[i][b.sites[j]]);
        f[9]=via==viaR-1; f[10]=kf<faraway?kf:faraway;f[11]=kr<faraway?kr:faraway;
        for(int k=0;k<16;k++)f[12+k]=(cand[k].mask>>a)&1;
    }
}
