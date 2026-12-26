// Reuse the physical 8-neighbor wave, corner rules and snapshot from P.
#include "../E-0020/posterior/worlds.cpp"

namespace {
struct Layout {
    int cols,rows,pad,fx,fy;
    bool island;
    double fit;
};
int site(const Snapshot& g,const Layout& a,int x,int y){
    return g.id(a.fx?g.w-1-x:x,a.fy?g.h-1-y:y);
}
struct Box{int l,r,t,b;};
Box box(const Snapshot& g,const Layout& a,int i,int j){
    int w=g.w-2*a.pad,h=g.h-2*a.pad;
    return {a.pad+i*w/a.cols,a.pad+(i+1)*w/a.cols-1,
            a.pad+j*h/a.rows,a.pad+(j+1)*h/a.rows-1};
}
std::vector<Layout> partitions(const Snapshot& g,double pisland){
    std::vector<Layout> all;
    for(int pad:{0,1}){
        int w=g.w-2*pad,h=g.h-2*pad;
        if(w<4||h<4)continue;
        for(int nx=std::max(2,w/10);nx<=std::min(w,std::max(2,w/6));++nx)
        for(int ny=std::max(2,h/10);ny<=std::min(h,std::max(2,h/6));++ny)
        for(int fx:{0,1})for(int fy:{0,1})for(bool island:{false,true}){
            Layout a{nx,ny,pad,fx,fy,island,0};
            double loss=0;
            for(int q:g.known){
                int x=q%g.s-1,y=q/g.s-1;
                if(fx)x=g.w-1-x;if(fy)y=g.h-1-y;
                double prob=.015;
                if(x>=pad&&x<g.w-pad&&y>=pad&&y<g.h-pad){
                    Box b=box(g,a,((x-pad+1)*nx-1)/w,((y-pad+1)*ny-1)/h);
                    double ux=std::abs(x-(int((b.l+b.r)/2)+.5)),uy=std::abs(y-(int((b.t+b.b)/2)+.5));
                    if(island){
                        double ex=ux/std::max(1.,.34*(b.r-b.l)),ey=uy/std::max(1.,.34*(b.b-b.t));
                        prob=ex*ex+ey*ey<.45?.88:ex*ex+ey*ey<1.3?.54:.06;
                        if(ux<1.1||uy<1.1)prob=std::max(prob,.34);
                    }else{
                        prob=(x>=b.l+1&&x<=b.r-2&&y>=b.t+1&&y<=b.b-2)?.94:
                             (x==b.r||y==b.b)?.09:.56;
                    }
                }
                loss+=g.possible[q]?(1-prob)*(1-prob):prob*prob;
            }
            a.fit=-loss*.7+std::log(std::max(.03,island?pisland:1-pisland));
            all.push_back(a);
        }
    }
    std::stable_sort(all.begin(),all.end(),[](auto& a,auto& b){return a.fit>b.fit;});
    if(all.size()>5)all.resize(5);
    return all;
}

struct Link {int a,b;Vec path;double score;};
Bits build_world(const Snapshot& g,const Layout& a,RNG& rng){
    Bits room(g.n,0);
    Vec centers;
    for(int j=0;j<a.rows;++j)for(int i=0;i<a.cols;++i){
        Box b=box(g,a,i,j);Vec best;double quality=-1e30;int chosen=0;
        for(int trial=0;trial<10;++trial){
            int x=std::min(b.r,(b.l+b.r)/2+rng.pick(2)),y=std::min(b.b,(b.t+b.b)/2+rng.pick(2));
            int rx=1+rng.pick(std::max(1,(b.r-b.l)/2-1)),ry=1+rng.pick(std::max(1,(b.b-b.t)/2-1));
            int left=b.l+rng.pick(2),right=std::max(x,b.r-1-rng.pick(2));
            int top=std::min(y,b.t+rng.pick(2)),bottom=std::max(y,b.b-1-rng.pick(2));
            Vec cells;double score=1.5*rng.real();
            for(int py=b.t;py<=b.b;++py){
                int trim=(py==top||py==bottom)?rng.pick(2):0;
                for(int px=b.l;px<=b.r;++px){
                    bool on=a.island?(std::pow(double(px-x)/rx,2)+std::pow(double(py-y)/ry,2)<=1.03):
                           py>=top&&py<=bottom&&px>=std::min(x,left+trim)&&px<=std::max(x,right-trim);
                    int q=site(g,a,px,py);
                    if(on){cells.push_back(q);if(g.memory[q]!='?')score+=g.possible[q]?1.:-3.;}
                }
            }
            if(score>quality){quality=score;best=std::move(cells);chosen=site(g,a,x,y);}
        }
        centers.push_back(chosen);for(int q:best)room[q]=1;
    }
    std::vector<Link> links;
    for(int i=0;i<int(centers.size());++i)for(int j:{(i%a.cols<a.cols-1?i+1:-1),i+a.cols}){
        if(j<0||j>=int(centers.size()))continue;
        Link best{i,j,{},-1e30};
        for(int order:{0,1}){
            int q=centers[i],z=centers[j]; Vec path{q};
            for(int k=0;k<2;++k){
                bool vertical=(order+k)%2;
                int diff=vertical?(z/g.s-q/g.s):(z%g.s-q%g.s);
                int step=(diff>0?1:-1)*(vertical?g.s:1);
                for(int n=0;n<std::abs(diff);++n){q+=step;path.push_back(q);}
            }
            double score=2.*rng.real();
            for(int v:path){
                if(!g.possible[v]){score=-1e30;break;}
                if(g.memory[v]!='?'&&!room[v])score+=2.;
            }
            if(score>best.score){best.score=score;best.path=std::move(path);}
        }
        if(!best.path.empty())links.push_back(std::move(best));
    }
    std::sort(links.begin(),links.end(),[](auto& a,auto& b){return a.score>b.score;});
    DSU components(int(centers.size()));
    for(auto& e:links)if(components.join(e.a,e.b)||e.score>2.||rng.real()<(a.island?.15:.30))
        for(int q:e.path)room[q]=1;
    return room;
}
}

extern "C" __declspec(dllexport) void rooms(const char* m,int w,int h,int x,int y,int bx,int by,
                 int tx,int ty,int fuel,int repair,float pisland,float* out){
    Snapshot g(m,w,h,x,y,bx,by,fuel,repair);
    auto layouts=partitions(g,pisland);
    struct Record{int bits,dist;double weight,error;};
    std::vector<Record> records;
    for(int i=0;i<int(layouts.size());++i)for(int j=0;j<4;++j){
        RNG rng{uint32_t(270301+i*11027+j*29009)};
        Bits road=build_world(g,layouts[i],rng);
        double disagreement=g.disagreement(road);
        g.constrain(road);
        Vec d; Bits first;g.wave(road,{g.p},-1,d,&first);
        int target=g.id(tx,ty);
        if(d[target]==inf)continue;
        double err=0.;
        for(int k=1;k<3;++k)if(g.measured[k]>=0){
            int nearest=inf;for(int z:g.sites[k])nearest=std::min(nearest,d[z]);
            err+=std::min(35,std::abs(nearest-g.measured[k]));
        }
        records.push_back({first[target],d[target],layouts[i].fit-layouts[0].fit-12*disagreement-.5*err,err});
    }
    if(records.empty())return;
    double maxw=-1e30,total=0,total2=0,ds=0,err=0;
    for(auto& v:records)maxw=std::max(maxw,v.weight);
    for(auto& v:records){
        double wt=std::exp(v.weight-maxw);total+=wt;total2+=wt*wt;ds+=wt*v.dist;err+=wt*v.error;
        for(int a=0;a<8;++a)if(v.bits&(1<<a)){out[a*5]+=float(wt);out[a*5+1]+=1;}
    }
    for(int a=0;a<8;++a){
        out[a*5]/=float(total);out[a*5+1]/=float(records.size());
        out[a*5+2]=float(ds/total);out[a*5+3]=float(err/total);out[a*5+4]=float(total*total/total2/20.);
    }
}
