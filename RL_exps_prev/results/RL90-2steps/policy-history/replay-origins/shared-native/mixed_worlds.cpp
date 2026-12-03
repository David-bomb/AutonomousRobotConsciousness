// Exact sensor agreement on sampled complete layouts that can also contain loops, rooms and diagonals.
#include "origin_witness.cpp"

namespace {
void decorate(vector<char>& layout,const vector<char>& fixed,int w,int h,mt19937& gen,int style){
    auto open=[&](int p){return layout[p]!='#';};
    if(style==2){
        vector<int> candidates;
        for(int y=1;y<h-1;y++)for(int x=1;x<w-1;x++){
            int p=y*w+x;
            if(fixed[p]=='?'&&!open(p)&&((open(p-w)&&open(p+w))||(open(p-1)&&open(p+1))))candidates.push_back(p);
        }
        shuffle(candidates.begin(),candidates.end(),gen);
        int excess=0;
        for(int y=1;y<h-1;y++)for(int x=1;x<w-1;x++)if(!((x%2)&&(y%2))&&open(y*w+x))excess++;
        excess=max(0,excess-(w/2)*(h/2)+1);
        int n=min<int>(candidates.size(),max(0,w*h/30-excess));
        for(int j=0;j<n;j++)layout[candidates[j]]='.';
    }else if(style==3){
        vector<int> centres;
        for(int y=3;y<h-3;y+=4)for(int x=3;x<w-3;x+=4)centres.push_back(y*w+x);
        shuffle(centres.begin(),centres.end(),gen);
        int remaining=w*h/110;
        for(int c:centres){
            if(!remaining)break;
            int radius=1+gen()%2;bool compatible=true;
            for(int y=-1;y<=1;y++)for(int x=-radius;x<=radius;x++)if(fixed[c+y*w+x]=='#')compatible=false;
            if(!compatible)continue;
            for(int y=-1;y<=1;y++)for(int x=-radius;x<=radius;x++)layout[c+y*w+x]='.';
            remaining--;
        }
    }
}

struct FieldReadings {
    Board b;
    vector<int> f,r,g;
    FieldReadings(const vector<char>& layout,int w,int h,const array<int,5>& sites)
    :b(layout.data(),w,h),f(b.dist(sites[0])),r(b.dist(sites[2])),g(b.dist(sites[4])){
        auto otherf=b.dist(sites[1]),otherr=b.dist(sites[3]);
        for(int i=0;i<w*h;i++){f[i]=min(f[i],otherf[i]);r[i]=min(r[i],otherr[i]);}
    }
    void add(int p,int fuel,int health,const array<int,5>& sites,double* votes)const{
        for(int a=0;a<8;a++){
            int q=b.known[p][a];if(q<0)continue;
            int nextfuel=(q==sites[0]||q==sites[1])?100:fuel-1;
            int nextrepair=(q==sites[2]||q==sites[3])?200:2*health-1;
            bool missfuel=q!=sites[4] && (nextfuel<=0 || (g[q]>nextfuel&&f[q]>nextfuel));
            bool missrepair=q!=sites[4] && (g[q]>nextrepair&&r[q]>nextrepair);
            double* v=votes+a*6;
            v[0]++;v[1]+=f[q]<f[p];v[2]+=f[q]==f[p];v[3]+=r[q]<r[p];
            v[4]+=missfuel;v[5]+=missfuel||missrepair;
        }
    }
};
}

extern "C" __declspec(dllexport) int mixed_worlds(const char* memory,int w,int h,int p,int prev,int goal,
        int fd,int rd,int pf,int pr,int fuel,int health,int first,int count,unsigned seed,double* out,int* stats){
    fill(out,out+192,0.);fill(stats,stats+12,0);
    OriginEvidence origin(memory,w,h,p,goal,fuel,health);
    auto sites=origin.site;
    vector<char> partial(memory,memory+w*h);partial[goal]='B';
    Board known(partial.data(),w,h);
    vector<int> firstmask;auto from=known.dist(p,&firstmask),before=known.dist(prev);
    int now[]={fd,rd},old[]={pf,pr};
    array<vector<Witness>,2> paths;array<vector<double>,2> cumulative;
    for(int s=0;s<2;s++){
        auto to=known.dist(sites[2*s]),other=known.dist(sites[2*s+1]);
        for(int j=0;j<w*h;j++)to[j]=min(to[j],other[j]);
        paths[s]=witnesses(known,p,prev,s,sites.data(),now,old,from,before,firstmask,to);
        double mass=0.;for(auto& item:paths[s]){mass+=item.mass;cumulative[s].push_back(mass);}
    }
    unordered_set<uint64_t> seen[2];mt19937 gen(seed);
    for(int t=0;t<2*count;t++){
        int guided=(t/4)%2,style=t%4;
        vector<char> fixed=partial,layout;
        if(guided)for(int s=0;s<2;s++)if(!paths[s].empty()){
            double x=generate_canonical<double,32>(gen)*cumulative[s].back();
            int i=int(lower_bound(cumulative[s].begin(),cumulative[s].end(),x)-cumulative[s].begin());
            reveal(fixed,w,paths[s][i]);
        }
        int* st=stats+6*guided;st[0]++;
        if(!completion(fixed,w,h,goal,gen,style==1?1:0,layout))continue;
        decorate(layout,fixed,w,h,gen,style);
        for(int j=0;j<w*h;j++)if(partial[j]!='?'&&((partial[j]=='#')!=(layout[j]=='#')))return -1;
        uint64_t key=1469598103934665603ULL;
        for(char c:layout){key^=uint64_t(c=='#');key*=1099511628211ULL;}
        if(!seen[guided].insert(key).second)continue;
        st[1]++;
        FieldReadings f(layout,w,h,sites);
        if(f.f[p]!=fd||f.r[p]!=rd||(pf>=0&&f.f[prev]!=pf)||(pr>=0&&f.r[prev]!=pr))continue;
        st[2]++;f.add(p,fuel,health,sites,out+guided*48);
        if(first && origin.matches(layout)>0){
            st[3]++;f.add(p,fuel,health,sites,out+(guided+2)*48);
        }
        if(style>=2)st[style+2]++;
    }
    for(int j=0;j<32;j++){double* v=out+j*6;if(v[0])for(int k=1;k<6;k++)v[k]/=v[0];}
    return 1;
}

extern "C" __declspec(dllexport) int mixed_full(const char* layout,int w,int h,int p,int goal,int fuel,int health,double* out){
    fill(out,out+48,0.);
    OriginEvidence e(layout,w,h,p,goal,fuel,health);
    vector<char> data(layout,layout+w*h);FieldReadings f(data,w,h,e.site);
    f.add(p,fuel,health,e.site,out);
    return 1;
}
