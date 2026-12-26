// Independent TRAIN layouts with newly sampled starts, supplies, goal and witness stations.
#include "spatial.cpp"
namespace {
vector<int> lengths(const vector<array<int,8>>& g,int start){
    vector<int>d(g.size(),99999),q{start};d[start]=0;
    for(size_t j=0;j<q.size();++j)for(int z:g[q[j]])if(z>=0&&d[z]==99999){
        d[z]=d[q[j]]+1;q.push_back(z);
    }
    return d;
}
}
extern "C" __declspec(dllexport) int augmented_walks(const char* input,int w,int h,int tier,uint32_t seed,
                                                       int maxrows,uint8_t* output){
    using namespace std;
    mt19937 gen(seed);
    vector<char> map(input,input+w*h);vector<int> cells;
    vector<array<int,8>> edges(w*h);
    for(int p=0;p<w*h;++p){
        edges[p].fill(-1);if(map[p]=='#')continue;
        cells.push_back(p);map[p]='.';
        for(int a=0;a<8;++a){
            int q=p+dx[a]+w*dy[a];
            if(input[q]!='#'&&input[p+dx[a]]!='#'&&input[p+w*dy[a]]!='#')edges[p][a]=q;
        }
    }
    constexpr int direct_min[]={28,38,48,58},m1_low[]={5,3,2,0},m1_width[]={4,4,3,3};
    constexpr int m2_low[]={7,5,3,1},m2_width[]={6,5,4,4};
    for(int attempt=0;attempt<28;++attempt){
        int start=cells[gen()%cells.size()];auto ds=lengths(edges,start);
        vector<int> goals;
        for(int p:cells)if(ds[p]>=direct_min[tier]&&ds[p]<=direct_min[tier]+26)goals.push_back(p);
        if(goals.empty())continue;
        int goal=goals[gen()%goals.size()],direct=ds[goal];auto dg=lengths(edges,goal);
        vector<int> firsts;
        for(int p:cells)if(ds[p]>=4&&ds[p]<=min(27,direct/2)&&ds[p]+dg[p]>=direct+2)firsts.push_back(p);
        shuffle(firsts.begin(),firsts.end(),gen);
        for(size_t i=0;i<min<size_t>(firsts.size(),16);++i){
            int first=firsts[i],m1=m1_low[tier]+gen()%m1_width[tier],m2=m2_low[tier]+gen()%m2_width[tier];
            auto df=lengths(edges,first);vector<int> second_pool;
            for(int p:cells)if(p!=start&&p!=goal&&p!=first&&df[p]>=4&&df[p]<=43&&
                ds[first]+df[p]+m2<min(direct,100)&&dg[p]+df[p]<=99&&dg[p]<=93)second_pool.push_back(p);
            if(second_pool.empty())continue;
            int second=second_pool[gen()%second_pool.size()],small=ds[first]+m1,other=ds[first]+df[second]+m2;
            if(small>=direct)continue;
            vector<int> extras;
            for(int p:cells)if(p!=start&&p!=goal&&p!=first&&p!=second&&ds[p]+dg[p]>direct&&ds[p]>=4)
                extras.push_back(p);
            if(extras.size()<2)continue;
            shuffle(extras.begin(),extras.end(),gen);
            bool fuel_first=gen()%2;
            map[first]=fuel_first?'F':'R';map[second]=fuel_first?'R':'F';map[extras[0]]='F';map[extras[1]]='R';
            map[start]='A';map[goal]='B';
            return sample_walks(map.data(),w,h,fuel_first?small:other,fuel_first?other:small,
                                gen(),maxrows,output);
        }
    }
    return 0;
}
