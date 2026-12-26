// Empirical transition probabilities for possible shortest paths toward each public F.
#include "fuel_walks.cpp"
#include <fstream>
#include <cstdint>

namespace {
using namespace std;
constexpr int bins=8,shape=bins*bins*bins*4;
using Counts=array<uint32_t,8>;
using Prob=array<double,8>;
vector<Counts> count_table(shape*9);
vector<Prob> probabilities(shape*9);
constexpr int site_keys=40*40*4;
vector<array<uint32_t,102>> site_observations(site_keys);
struct Frame{int shape_key,site_key;array<int,8> local;};
int bucket(int x){
    if(x<=2)return max(0,x);
    if(x<=5)return 3;
    if(x<=9)return 4;
    if(x<=15)return 5;
    if(x<=24)return 6;
    return 7;
}
Frame frame(int p,int goal,int w,int rem){
    int x=p%w,y=p/w,ax=goal%w-x,ay=goal/w-y;
    bool swap_axis=abs(ay)>abs(ax);
    if(swap_axis){swap(ax,ay);swap(x,y);}
    int sx=ax<0?-1:1,sy=ay<0?-1:1;
    int u=abs(ax),v=abs(ay),parity=2*(x%2)+y%2;
    Frame f{((bucket(u)*bins+bucket(v))*bins+bucket(rem-u))*4+parity,
            (min(39,u)*40+min(39,v))*4+parity,{}};
    for(int a=0;a<8;++a){
        int ux=sx*(swap_axis?dy[a]:dx[a]),uy=sy*(swap_axis?dx[a]:dy[a]);
        for(int k=0;k<8;++k)if(dx[k]==ux&&dy[k]==uy){f.local[a]=k;break;}
    }
    return f;
}
void smooth(){
    for(int s=0;s<shape;++s){
        auto& base=count_table[9*s+8];double total=8.;
        for(auto n:base)total+=n;
        for(int prev=0;prev<9;++prev){
            const auto& c=count_table[9*s+prev];double z=12.;
            for(auto n:c)z+=n;
            for(int a=0;a<8;++a)
                probabilities[9*s+prev][a]=(c[a]+12.*(base[a]+1.)/total)/z;
        }
    }
}
}

extern "C" __declspec(dllexport) int grammar_add(const char* grid,int w,int h){
    using namespace std;
    auto g=edges(grid,w,h,false,false);vector<int> f;
    for(int p=0;p<w*h;++p)if(grid[p]=='F')f.push_back(p);
    if(f.size()!=2)return -1;
    array<vector<int>,2> d{distance(g,{f[0]}),distance(g,{f[1]})};
    int examples=0;
    for(int k=0;k<2;++k)for(int p=0;p<w*h;++p){
        int length=d[k][p];if(length==inf||!length)continue;
        auto fr=frame(p,f[k],w,length);auto& bins_by_length=site_observations[fr.site_key];
        ++bins_by_length[101];
        if(length>d[1-k][p]||length>100)continue;
        ++bins_by_length[length];++examples;
        int choices=0;for(int q:g[p])if(q>=0&&d[k][q]==length-1)++choices;
        if(!choices)return -2;
        // 840 is divisible by every possible number of equally short moves from one through eight.
        uint32_t mass=840/choices;
        for(int a=0;a<8;++a)if(g[p][a]>=0&&d[k][g[p][a]]==length-1){
            int to=fr.local[a];count_table[fr.shape_key*9+8][to]+=mass;
            for(int prev=0;prev<8;++prev){
                int q=g[p][reverse_dir[prev]];
                if(q>=0&&d[k][q]==length+1&&d[k][q]<=d[1-k][q])
                    count_table[fr.shape_key*9+fr.local[prev]][to]+=mass;
            }
        }
    }
    return examples;
}

extern "C" __declspec(dllexport) int grammar_io(const char* path,int save){
    using namespace std;
    auto size=count_table.size()*sizeof(Counts),bytes=site_observations.size()*sizeof(site_observations[0]);
    if(save){
        ofstream f(path,ios::binary);f.write((char*)count_table.data(),size);f.write((char*)site_observations.data(),bytes);
        return f.good();
    }
    ifstream f(path,ios::binary);f.read((char*)count_table.data(),size);f.read((char*)site_observations.data(),bytes);
    if(!f.good())return 0;smooth();return 1;
}

extern "C" __declspec(dllexport) int grammar_predict(const char* grid,int w,int h,int pos,int prev,
                       int gauge,int repair,int old_fuel,double* out){
    using namespace std;
    fill(out,out+8*3,0.);
    if(gauge<=0||gauge>100)return 0;
    vector<int> f,r;
    for(int p=0;p<w*h;++p){if(grid[p]=='F')f.push_back(p);if(grid[p]=='R')r.push_back(p);}
    if(f.size()!=2||r.size()!=2)return -1;
    auto known=edges(grid,w,h,false,false),g=edges(grid,w,h,true,false);
    auto from=distance(known,{pos}),before=distance(known,{prev}),lower_start=distance(g,{pos});
    auto to_f=distance(known,f),to_r=distance(known,r);
    for(int goal:f){
        auto lower=distance(g,{goal});if(lower[pos]>gauge)continue;
        auto root=frame(pos,goal,w,gauge);auto& bins_by_length=site_observations[root.site_key];
        double mass=bins_by_length[gauge]+.30*(bins_by_length[gauge-1]+(gauge<100?bins_by_length[gauge+1]:0))+.05;
        double prior=mass/(bins_by_length[101]+1.);
        Layer last(w*h),next(w*h),basic(w*h),new_basic(w*h);
        last[goal].fill(1.);basic[goal].fill(1.);
        for(int rem=1;rem<gauge;++rem){
            int t=gauge-rem;
            for(int p=0;p<w*h;++p){
                auto& value=next[p];auto& reference=new_basic[p];
                value.fill(0.);reference.fill(0.);
                if(lower[p]>rem||lower_start[p]>t||from[p]<t||to_f[p]<rem||t+to_r[p]<repair)continue;
                if(old_fuel>=0&&abs(old_fuel-rem)>before[p])continue;
                auto fr=frame(p,goal,w,rem);int key=9*fr.shape_key;
                for(int a=0;a<8;++a){
                    int q=g[p][a];if(q<0||lower[q]>=rem)continue;
                    int dest=fr.local[a];
                    for(int old=0;old<8;++old)if(a!=reverse_dir[old]){
                        value[old]+=probabilities[key+fr.local[old]][dest]*last[q][a];
                        reference[old]+=probabilities[key+8][dest]*basic[q][a];
                    }
                }
            }
            next.swap(last);new_basic.swap(basic);
        }
        auto& root_prob=probabilities[9*root.shape_key+8];
        for(int a=0;a<8;++a){
            int q=known[pos][a];if(q<0)continue;
            double first=root_prob[root.local[a]];
            out[3*a]+=prior*first*last[q][a];out[3*a+1]+=first*last[q][a];
            out[3*a+2]+=prior*first*basic[q][a];
        }
    }
    for(int j=0;j<3;++j){
        double total=0.;for(int a=0;a<8;++a)total+=out[3*a+j];
        if(total)for(int a=0;a<8;++a)out[3*a+j]/=total;
    }
    return 1;
}
