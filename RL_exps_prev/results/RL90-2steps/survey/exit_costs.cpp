// Travel costs to the marked exit through the partial map under fixed unknown-terrain prices.
#include "fuel_walks.cpp"
#include <queue>
#include <string>

extern "C" __declspec(dllexport) int exit_costs(const char* input,int w,int h,int pos,int goal,double* out) {
    using namespace std;
    string map(input,w*h);
    map[goal]='B';
    bool square=false;
    for (int p=0;p<w*h;++p)
        if ((p%w)%2==0 && (p/w)%2==0 && map[p]!='#' && map[p]!='?') square=true;
    for (int mode=0;mode<7;++mode) {
        auto e=edges(map.c_str(),w,h,mode!=1,mode==6&&!square);
        vector<double> dist(w*h,1e5);
        using Item=pair<double,int>;
        priority_queue<Item,vector<Item>,greater<Item>> pending;
        pending.push({0,goal});dist[goal]=0;
        while (!pending.empty()) {
            auto [cost,p]=pending.top();pending.pop();
            if(cost>dist[p])continue;
            for (int a=0;a<8;++a) {
                int q=e[p][a];
                if(q<0)continue;
                bool uncertain=map[p]=='?'||map[q]=='?';
                if (a>=4) uncertain=uncertain||map[p+dx[a]]=='?'||map[p+w*dy[a]]=='?';
                constexpr double tolls[]={0.,0.,.4,1.,2.5,1.,.8};
                double price=1.;
                if (uncertain) price+=tolls[mode]*(a>=4?2.:1.);
                if (mode==5 && uncertain && a>=4) price+=8.;
                double total=cost+price;
                if (total<dist[q]) {dist[q]=total;pending.push({total,q});}
            }
        }
        for(int a=0;a<8;++a) {
            int q=pos+dx[a]+w*dy[a];
            out[a*7+mode]=min(200.,dist[q]);
        }
    }
    return 1;
}
