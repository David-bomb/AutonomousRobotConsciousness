// Ordered parallel passages inferred from a single observed typed map.
#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <vector>

namespace {
struct Point { int x,y; };
struct Hypothesis { double fit; std::vector<int> rows; };
struct Span { int row, in, out; double begin; };
struct Draw { double score; std::array<double,24> slopes{}; };
constexpr int mx[8]={0,1,0,-1,1,1,-1,-1}, my[8]={-1,0,1,0,-1,1,1,-1};
bool road(char c){return c!='#'&&c!='?';}

struct Grid {
    int w,h; std::vector<std::string> rows; std::vector<Point> sites;
    std::vector<int> type; Point pos,goal;
    char at(int x,int y) const {return x<0||y<0||x>=w||y>=h?'#':rows[y][x];}
};

std::vector<Hypothesis> orders(const Grid& g){
    std::vector<double> emission(g.h,0);
    for(int y=0;y<g.h;++y){
        double yes=0,no=0;
        for(int x=0;x<g.w;++x){
            char c=g.at(x,y);
            if(c=='?') continue;
            double strength = (x>g.w*.20 && x<g.w*.80) ? 1.0:.15;
            if(road(c)) yes+=strength; else no+=strength;
        }
        emission[y]=2.25*std::min(yes,5.) - 3.2*std::min(no,7.);
    }
    constexpr int keep=14;
    std::vector<std::vector<Hypothesis>> end(g.h);
    std::vector<Hypothesis> final;
    auto prune=[keep](std::vector<Hypothesis>& list){
        std::stable_sort(list.begin(),list.end(),[](const auto& a,const auto& b){return a.fit>b.fit;});
        if(list.size()>keep) list.resize(keep);
    };
    for(int y=0;y<g.h;++y){
        if(y<6) end[y].push_back({-.55*y+emission[y],{y}});
        for(int gap=2;gap<=5&&gap<=y;++gap){
            for(const auto& parent:end[y-gap]){
                Hypothesis child=parent;
                child.fit+=emission[y]-1.38;
                child.rows.push_back(y); end[y].push_back(std::move(child));
            }
        }
        prune(end[y]);
        if(y>=g.h-6) for(auto p:end[y]){
            if(p.rows.size()<2) continue;
            p.fit-=.55*(g.h-1-y);
            final.push_back(std::move(p));
        }
    }
    prune(final);
    return final;
}

std::pair<int,double> connector(const Grid& g,int a,int b,bool right){
    double best=-1e9; int best_x=0;
    for(int offset=0;offset<std::min(g.w,std::max(3,int(g.w*.23)+1));++offset){
        int x=right ? g.w-1-offset : offset;
        double fit=-.24*std::abs(offset-std::max(1.,g.w*.09));
        for(int y=a;y<=b;++y){
            char c=g.at(x,y);
            if(c=='#') fit-=8.;
            else if(road(c)) fit+=(y==a||y==b)?.12:2.5;
        }
        if(fit>best){best=fit;best_x=x;}
    }
    return {best_x,best};
}

struct Projection {double s, side;};
Projection project(Point p,const std::vector<Span>& spans){
    Projection best{0,1e9};
    for(size_t i=0;i<spans.size();++i){
        const auto& v=spans[i];
        int q=std::clamp(p.x,std::min(v.in,v.out),std::max(v.in,v.out));
        double error=std::abs(p.x-q)+std::abs(p.y-v.row);
        if(error<best.side) best={v.begin+std::abs(q-v.in),error};
        if(i+1==spans.size())continue;
        int z=std::clamp(p.y,v.row,spans[i+1].row);
        error=std::abs(p.x-v.out)+std::abs(p.y-z);
        if(error<best.side) best={v.begin+std::abs(v.in-v.out)+z-v.row,error};
    }
    return best;
}
double length(Projection a,Projection b){
    return std::abs(a.s-b.s)+a.side+b.side;
}

void candidates(const Grid& g, bool transposed,int goal_site,int sensed_f,int sensed_r,
                const std::array<double,2>& seen,std::vector<Draw>& result){
    for(const auto& item:orders(g))for(int variant=0;variant<2;++variant){
        int previous=variant ? 1 : g.w-2;
        double distance=0, score=item.fit;
        std::vector<Span> spans;
        for(size_t i=0;i<item.rows.size();++i){
            bool right=(i+variant)%2;
            int next=right ? g.w-2 : 1;
            if(i+1<item.rows.size()){
                auto [x,fit]=connector(g,item.rows[i],item.rows[i+1],right);
                next=x; score+=fit;
            }
            spans.push_back({item.rows[i],previous,next,distance});
            distance+=std::abs(previous-next);
            if(i+1<item.rows.size()) distance+=item.rows[i+1]-item.rows[i];
            previous=next;
        }
        std::vector<Projection> targets;
        for(auto p:g.sites) targets.push_back(project(p,spans));
        Projection here=project(g.pos,spans);
        score-=1.4*std::min(here.side,7.);
        std::array<double,2> near{1e8,1e8};
        for(size_t i=0;i<targets.size();++i){
            score-=.55*std::min(targets[i].side,7.);
            if(i)near[g.type[i]-1]=std::min(near[g.type[i]-1],length(here,targets[i]));
        }
        int readings[2]={sensed_f,sensed_r};
        for(int k=0;k<2;++k) if(readings[k]>=0)
            score-=.55*std::min(30.,std::abs(near[k]-readings[k]));
        int first=0;
        double best=1e30;
        for(size_t i=0;i<targets.size();++i){
            if(i && g.sites[i].x==g.pos.x && g.sites[i].y==g.pos.y)continue;
            for(size_t j=0;j<targets.size();++j){
                if(j && (!i||g.type[i]==g.type[j]))continue;
                double leg1=length(here,targets[i]),leg2=i==j?0.:length(targets[i],targets[j]);
                double total=leg1+leg2+(j?length(targets[j],targets[0]):0.);
                double cost=total;
                for(int k=1;k<=2;++k) if(readings[k-1]>=0){
                    double delay=g.type[i]==k ? leg1 : (g.type[j]==k?leg1+leg2:total);
                    cost+=1.65*(1-seen[k-1])*delay;
                }
                if(cost<best){best=cost;first=int(i);}
            }
        }
        Draw draw{}; draw.score=score;
        std::array<int,3> points{0,goal_site,first};
        for(int a=0;a<8;++a){
            Point q{g.pos.x+(transposed?my[a]:mx[a]),g.pos.y+(transposed?mx[a]:my[a])};
            auto n=project(q,spans);
            for(int t=0;t<3;++t){
                auto target=targets[points[t]];
                draw.slopes[a*3+t]=std::clamp(length(here,target)-length(n,target),-3.,3.);
            }
        }
        result.push_back(draw);
    }
}
}

extern "C" __declspec(dllexport) void corridor_model(const char* cells,int w,int h,int x,int y,
    int gx,int gy,int target_x,int target_y,int sensed_f,int sensed_r,float* gate,float* slope){
    Grid orig{w,h,{},{{gx,gy}},{0},{x,y},{gx,gy}};
    for(int j=0;j<h;++j) orig.rows.emplace_back(cells+j*w,w);
    std::array<double,2> seen{};
    int known=0, open=0, square=0, straight[2]={}, capped[2]={}, markers=0;
    int target=0;
    for(int j=0;j<h;++j)for(int i=0;i<w;++i){
        char c=orig.at(i,j);
        known+=c!='?'; open+=road(c);
        if(road(c)){
            bool hor=road(orig.at(i-1,j))&&road(orig.at(i+1,j));
            bool ver=road(orig.at(i,j-1))&&road(orig.at(i,j+1));
            straight[0]+=hor;straight[1]+=ver;
            capped[0]+=hor&&orig.at(i,j-1)=='#'&&orig.at(i,j+1)=='#';
            capped[1]+=ver&&orig.at(i-1,j)=='#'&&orig.at(i+1,j)=='#';
            square+=road(orig.at(i+1,j))&&road(orig.at(i,j+1))&&road(orig.at(i+1,j+1));
        }
        if(c!='F'&&c!='R')continue;
        int kind=c=='F'?1:2;
        orig.sites.push_back({i,j});orig.type.push_back(kind);++markers;
        if(i==target_x&&j==target_y)target=int(orig.sites.size()-1);
        bool full=true;
        for(int k=-1;k<=1;++k)for(int l=-1;l<=1;++l)if(orig.at(i+k,j+l)=='?') full=false;
        if(full)seen[kind-1]=1.;
    }
    std::vector<Draw> draws;
    Grid flip{h,w,std::vector<std::string>(w,std::string(h,'?')),{},orig.type,{y,x},{gy,gx}};
    for(int j=0;j<h;++j)for(int i=0;i<w;++i) flip.rows[i][j]=orig.rows[j][i];
    for(auto p:orig.sites)flip.sites.push_back({p.y,p.x});
    candidates(orig,false,target,sensed_f,sensed_r,seen,draws);
    candidates(flip,true,target,sensed_f,sensed_r,seen,draws);
    double top=-1e30,sum=0,ess=0;
    for(auto& d:draws)top=std::max(top,d.score);
    for(auto& d:draws){
        double wt=std::exp(.65*(d.score-top));sum+=wt;ess+=wt*wt;
        for(int i=0;i<24;++i)slope[i]+=float(wt*d.slopes[i]);
    }
    if(sum>0)for(int i=0;i<24;++i)slope[i]/=float(sum);
    double along=std::max(straight[0],straight[1]),across=std::min(straight[0],straight[1]);
    double best_caps=std::max(capped[0],capped[1]);
    auto align=[&](bool col){
        std::vector<int> bins(col?w:h);
        for(auto p:orig.sites)++bins[col?p.x:p.y];
        double matching=0.;
        for(int n:bins)matching+=n*(n-1);
        return matching/std::max(1,markers*(markers+1));
    };
    const double g[12]={double(open)/std::max(1,known),double(square)/std::max(1,open),
        (along-across)/(along+across+1),along/std::max(1,open),best_caps/std::max(1,open),
        std::log1p(known)/6.,double(known)/(w*h),std::max(align(true),align(false)),
        std::abs(align(true)-align(false)),top/std::max(10,known),
        sum?ess/(sum*sum):0.,double(markers)/12.};
    for(int i=0;i<12;++i)gate[i]=float(g[i]);
}
