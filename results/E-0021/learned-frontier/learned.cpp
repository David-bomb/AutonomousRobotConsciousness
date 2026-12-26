#include "../frontier/frontier.cpp"

namespace {
constexpr int channels=84;
int padded(const Grid& g,int q){return g.id(q%g.w,q/g.w);}
bool free_cell(char c){return c!='#'&&c!='?';}
}

extern "C" __declspec(dllexport) int lf_points(const char* mem,int w,int h,int pos,int b,
    int last,int moved,int f,int r,int* out,int* prefix,unsigned char* mask,float* need,float* aux){
    Grid g(mem,w,h);int p=padded(g,pos),goal=padded(g,b),gauges[]={f,r};
    Vec from=known_from(g,p);
    int n=0;
    for(int z=0;z<w*h;++z){
        int q=padded(g,z);prefix[z]=from[q];
        if(from[q]<inf && free_cell(g.cell[q]) && (q==goal||g.unknown[q]))out[n++]=z;
    }
    for(int k=0;k<2;++k)if(!g.sites[k].empty()){
        bool soft=std::any_of(g.sites[k].begin(),g.sites[k].end(),[&](int v){return g.center[v]!=0;});
        float seen=forced_anywhere(g,k==0?'F':'R')?1.f:(soft?.83f:0.f);
        need[k]=(k==0?1.9f:1.7f)*(1.f-.95f*seen);
    }
    for(int a=0;a<8;++a)if(g.edge[p][a]==1){
        mask[a]=1;int q=p+g.delta[a];
        Vec d=known_from(g,q);
        for(int i=0;i<n;++i)prefix[(a+1)*w*h+out[i]]=d[padded(g,out[i])];
        float* v=aux+a*7;
        v[0]=g.unknown[q]/5.f;v[1]=moved&&last>=0&&g.delta[a]==-g.delta[last];
        v[2]=float(cheb(g,p,goal)-cheb(g,q,goal));
        for(int k=0;k<2;++k){
            int best=inf;for(int z:g.sites[k])best=std::min(best,cheb(g,q,z));
            v[3+k]=gauges[k]>0 && best>=gauges[k];v[5+k]=g.cell[q]==(k==0?'F':'R');
        }
    }
    return n;
}

extern "C" __declspec(dllexport) void lf_pairs(const char* mem,int w,int h,const int* points,int np,
                                              const int* targets,int nt,float* features){
    Grid g(mem,w,h);
    int wall=0,open=0;
    int bins[4][2]={};
    for(int i=0;i<w*h;++i){
        char c=mem[i];if(c=='?')continue;
        wall+=c=='#';open+=c!='#';++bins[(i%w%2)+2*((i/w)%2)][c!='#'];
    }
    float ratio=float(wall)/std::max(1,wall+open);
    auto channel=[&](int x,int y){
        if(x<0||x>=w||y<0||y>=h)return -1.f;
        char c=mem[x+w*y];return c=='?'?0.f:(c=='#'?-1.f:1.f);
    };
    for(int j=0;j<nt;++j){
        int target=targets[j],z=padded(g,target),tx=target%w,ty=target/w;
        Vec lower=g.distances({z},2),known=known_from(g,z);
        Field weighted=residual_routes(g,{{0.f,z}},ratio);
        for(int i=0;i<np;++i){
            int q=points[i],v=padded(g,q),x=q%w,y=q/w,ax=std::abs(tx-x),ay=std::abs(ty-y);
            int sx=tx>=x?1:-1,sy=ty>=y?1:-1;
            bool swap=ay>ax;
            float* dst=features+(i*nt+j)*channels;
            // First three values are unscaled physical distances used to bound predictions.
            dst[0]=float(std::min(lower[v],10000)); dst[1]=std::min(weighted[v],10000.f);
            dst[2]=float(std::min(known[v],10000)); dst[3]=std::log1p(dst[0])/4;
            dst[4]=std::log1p(dst[1])/4;dst[5]=std::min(2.f,std::log1p(dst[2])/4);
            dst[6]=known[v]<inf;dst[7]=float(std::min(ax,ay))/std::max(1,std::max(ax,ay));
            dst[8]=float(std::max(ax,ay))/40;dst[9]=ratio;dst[10]=float(open+wall)/(w*h);
            dst[11]=float(std::min(x,w-1-x))/w;dst[12]=float(std::min(y,h-1-y))/h;
            dst[13]=float(std::min(tx,w-1-tx))/w;dst[14]=float(std::min(ty,h-1-ty))/h;
            dst[15]=std::log1p(float(w*h))/8;dst[16]=g.unknown[v]/8.f;
            dst[17]=std::min(4.f,(dst[1]+1)/(dst[0]+1));
            dst[18]=float(ax+ay)/(std::max(ax,ay)+1.f);
            int parity=(x%2)+2*(y%2);
            for(int k=0;k<4;++k){auto& row=bins[k^parity];dst[19+k]=(row[1]+1.f)/(row[1]+row[0]+2.f);}
            dst[23]=g.unknown[z]/8.f;
            // Two aligned 5x5 patches preserve the directed first choice near either endpoint.
            int at=24;
            for(int end=0;end<2;++end)for(int a=-2;a<=2;++a)for(int b=-2;b<=2;++b){
                int dx=(swap?b:a)*sx,dy=(swap?a:b)*sy;
                dst[at++]=channel(end?tx-dx:x+dx,end?ty-dy:y+dy);
            }
            // Fractions of walls and uncertainty on the direct segment and both elbows.
            for(int shape=0;shape<3;++shape){
                int blocked=0,unknown=0,steps=shape?ax+ay:std::max(ax,ay);
                for(int s=0;s<=steps;++s){
                    int xx=x,yy=y;
                    if(shape==0){xx+=int(std::round((tx-x)*s/double(std::max(1,steps))));yy+=int(std::round((ty-y)*s/double(std::max(1,steps))));}
                    if(shape==1){xx+=sx*std::min(s,ax);yy+=sy*std::max(0,s-ax);}
                    if(shape==2){yy+=sy*std::min(s,ay);xx+=sx*std::max(0,s-ay);}
                    float val=channel(xx,yy);blocked+=val<0;unknown+=val==0;
                }
                dst[at++]=float(blocked)/(steps+1);dst[at++]=float(unknown)/(steps+1);
            }
            dst[80]=float(x%2==tx%2);dst[81]=float(y%2==ty%2);
            dst[82]=std::min(4.f,(dst[0]+1)/(std::max(ax,ay)+1));
            dst[83]=std::min(4.f,(dst[2]+1)/(dst[1]+1));
        }
    }
}
