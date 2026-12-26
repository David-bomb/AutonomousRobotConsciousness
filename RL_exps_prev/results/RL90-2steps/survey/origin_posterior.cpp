// Reweight hypothetical maps by the TRAIN distribution of initial resource certificates.
// No hidden start, true terrain, identifier, or generator seed enters inference.
#include "posterior.cpp"
namespace {
struct Origin{int p,walk;double prior;};
vector<Origin> origins(const Board& b,int pos,const vector<int>& from,bool initial){
    if(initial)return {{pos,0,1.}};
    vector<int> centers,visible;
    for(int u=0;u<b.w*b.h;++u){
        if(b.m[u]!='?'&&b.m[u]!='F'&&b.m[u]!='R')visible.push_back(u);
        if(from[u]>45||b.m[u]!='.')continue;
        bool all=true;
        for(int j=-1;j<=1;++j)for(int i=-1;i<=1;++i)if(b.m[u+i+j*b.w]=='?')all=false;
        if(all)centers.push_back(u);
    }
    vector<Origin> out;
    for(int a:centers){
        auto ds=b.dist(a);int missed=0;
        for(int v:visible){
            int vx=v%b.w,vy=v/b.w;bool explained=false;
            for(int j=-1;j<=1&&!explained;++j)for(int i=-1;i<=1&&!explained;++i){
                int x=vx+i,y=vy+j;if(x<=0||x>=b.w-1||y<=0||y>=b.h-1)continue;
                int z=x+y*b.w;explained=(ds[z]+from[z]==from[a]);
            }
            missed+=!explained;
        }
        int extra=2*((missed+4)/6);
        out.push_back({a,from[a]+extra,exp(-min(40,missed)*.16)});
    }
    stable_sort(out.begin(),out.end(),[](auto a,auto b){return a.prior>b.prior;});
    if(out.size()>5)out.resize(5);
    if(out.empty())out.push_back({pos,0,.08});
    return out;
}
double outside_band(int x,int low,int high){return max(0,low-x)+max(0,x-high);}
struct Certificate{double energy;int first,next;};
Certificate certificate(const Latent& z,const vector<Origin>& start,int w,int h,int fuel,int hp){
    const int lo[]={9,11,13,15},hi[]={13,14,17,18},direct[]={28,38,48,58};
    const int min1[]={5,3,2,0},max1[]={8,6,4,2},min2[]={7,5,3,1},max2[]={12,9,6,4};
    Certificate best{80.,-1,-1};
    for(auto o:start)for(int wiggle:{0,2,6}){
        int t=o.walk+wiggle,f=fuel+t,r=hp+t/2;
        if(max(f,r)>99)continue;
        int type=f<r?0:1,small=min(f,r),large=max(f,r),b=z.d[4][o.p];
        for(int tier=0;tier<4;++tier){
            if(min(w/2,h/2)<lo[tier]||max(w/2,h/2)>hi[tier])continue;
            double geometry=.40*outside_band(b,direct[tier],direct[tier]+26)
                +.6*max(0,large-b+1)-log(max(.0001,o.prior))+.2*wiggle;
            for(int idx=0;idx<2;++idx)for(int j=0;j<2;++j){
                int a=type*2+idx,c=(1-type)*2+j,da=z.d[a][o.p],leg=z.d[c][z.site[a]];
                double err=geometry+.65*outside_band(da,4,min(27,b/2))+.55*outside_band(leg,4,43)
                    +.55*max(0,b+2-da-z.d[4][z.site[a]])+.3*max(0,z.d[4][z.site[c]]+leg-99);
                err+=1.18*outside_band(small-da,min1[tier],max1[tier])
                    +.95*outside_band(large-da-leg,min2[tier],max2[tier]);
                for(int extra:{a^1,c^1})err+=.38*(max(0,b+1-z.d[extra][o.p]-z.d[4][z.site[extra]])+max(0,4-z.d[extra][o.p]));
                if(err<best.energy)best={err,a,c};
            }
        }
    }
    return best;
}
}
extern "C" __declspec(dllexport) void origin_forecast(const char* grid,int w,int h,int pos,int previous,const int* sites,
    const int* now,const int* old,int fuel,int hp,int attempts,double* out){
    constexpr int cols=16;fill(out,out+8*cols,0.);
    Board board(grid,w,h);vector<int> first;auto from=board.dist(pos,&first),before=board.dist(previous);
    auto source=origins(board,pos,from,old[0]<0);
    array<vector<Witness>,2> samples;array<vector<double>,2> cumulative;
    for(int k=0;k<2;++k){
        auto to=board.dist(sites[2*k]),other=board.dist(sites[2*k+1]);
        for(int p=0;p<w*h;++p)to[p]=min(to[p],other[p]);
        samples[k]=witnesses(board,pos,previous,k,sites,now,old,from,before,first,to);
        double total=0.;for(auto& k0:samples[k]){total+=k0.mass;cumulative[k].push_back(total);}
    }
    mt19937 gen(1478317);vector<array<double,8*cols>> evidence;vector<array<double,3>> weights;
    array<double,3> peak{-1.e9,-1.e9,-1.e9};
    for(int trial=0;trial<attempts;++trial){
        vector<char> proposed(grid,grid+w*h),result;
        for(int k=0;k<2;++k)if(!samples[k].empty()){
            double x=generate_canonical<double,32>(gen)*cumulative[k].back();
            reveal(proposed,w,samples[k][lower_bound(cumulative[k].begin(),cumulative[k].end(),x)-cumulative[k].begin()]);
        }
        if(!completion(proposed,w,h,sites[4],gen,trial%4,result))continue;
        Board fake(result.data(),w,h);Latent z;
        for(int j=0;j<5;++j){z.site[j]=sites[j];z.d[j]=fake.dist(sites[j]);}
        z.thresholds();double gauge=0.;
        for(int k=0;k<2;++k){int dk=z.nearest(k,pos);
            gauge+=abs(dk-now[k]);
            if(old[k]>=0)gauge+=3*abs((z.nearest(k,previous)-dk)-(old[k]-now[k]));
        }
        auto cert=certificate(z,source,w,h,fuel,hp);
        array<double,3> lw={-.95*gauge,-1.1*gauge-.35*cert.energy,-1.6*gauge-.88*cert.energy};
        weights.push_back(lw);for(int k=0;k<3;k++)peak[k]=max(peak[k],lw[k]);
        array<double,8*cols> v{};
        for(int a=0;a<8;++a){int q=fake.known[pos][a];if(q<0)continue;
            int f=fuel,hleft=2*hp-1;z.step(q,f,hleft);auto p=v.data()+a*cols;
            for(int j=0;j<3;j++){p[2*j]=z.nearest(0,q)<z.nearest(0,pos);p[2*j+1]=z.nearest(1,q)<z.nearest(1,pos);}
            if(cert.first>=0){p[6]=z.d[cert.first][q]<z.d[cert.first][pos];p[7]=z.d[cert.next][q]<z.d[cert.next][pos];}
            p[8]=z.d[4][q]<z.d[4][pos];p[9]=z.viable(q,f,hleft,0);p[10]=z.viable(q,f,hleft,1);
            p[11]=z.viable(q,f,hleft,2);
        }evidence.push_back(v);
    }
    if(evidence.empty())return;
    array<double,3> total{};for(size_t j=0;j<weights.size();++j){
        array<double,3> mass{};
        for(int k=0;k<3;k++){mass[k]=exp(weights[j][k]-peak[k]);total[k]+=mass[k];}
        for(int a=0;a<8;++a)for(int c=0;c<12;++c)out[a*cols+c]+=mass[c<6?c/2:2]*evidence[j][a*cols+c];
    }
    for(int a=0;a<8;++a){for(int c=0;c<12;c++)out[a*cols+c]/=total[c<6?c/2:2];
        out[a*cols+12]=exp(max(-40.,peak[2])*.15);out[a*cols+13]=total[2]/weights.size();
        out[a*cols+14]=exp(max(-40.,peak[0])*.25);out[a*cols+15]=source.front().prior;}
}
