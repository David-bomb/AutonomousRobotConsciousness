// Measured and possible route lengths for choosing the next service. No hidden cell query.
#include "survey.cpp"
namespace {
struct OrderMap{
    string memory;int w=0,h=0,g=-1;
    vector<int> points;
    vector<vector<int>> known,guess,sparse;
    void reset(const char* map,int width,int height,int goal){
        if(w==width&&h==height&&g==goal&&memory==map)return;
        memory=map;w=width;h=height;g=goal;
        points.clear();
        for(char symbol:{'F','R'})for(int p=0;p<w*h;++p)if(memory[p]==symbol)points.push_back(p);
        points.push_back(goal);
        known.clear();guess.clear();sparse.clear();
        graph.build(map,w,h,goal);
        vector<array<int,8>> optimism(w*h),lattice(w*h);
        for(int u=0;u<w*h;++u){
            optimism[u].fill(-1);lattice[u].fill(-1);
            if(memory[u]=='#'||u%w==0||u%w==w-1||u/w==0||u/w==h-1)continue;
            auto open=[&](int p){return memory[p]!='#'&&p%w!=0&&p%w!=w-1&&p/w!=0&&p/w!=h-1;};
            auto narrow=[&](int p){return (p==goal||memory[p]!='?'||(p%w)%2||(p/w)%2);};
            for(int a=0;a<8;++a){
                int x=u+dx[a],y=u+dy[a]*w,v=x+dy[a]*w;
                if(!open(x)||!open(y)||!open(v))continue;
                optimism[u][a]=v;
                if(narrow(u)&&narrow(x)&&narrow(y)&&narrow(v))lattice[u][a]=v;
            }
        }
        for(int p:points){
            known.push_back(graph.distances(p,graph.edges).d);
            guess.push_back(graph.distances(p,optimism).d);
            sparse.push_back(graph.distances(p,lattice).d);
        }
    }
};
thread_local OrderMap order_map;
}
extern "C" __declspec(dllexport) void order_fields(const char* map,int w,int h,int pos,int goal,int* out){
    order_map.reset(map,w,h,goal);
    for(int j=0;j<5;++j)for(int k=0;k<6;++k){
        int point=k==5?pos:order_map.points[k],offset=(j*6+k)*3;
        out[offset]=order_map.known[j][point];out[offset+1]=order_map.guess[j][point];out[offset+2]=order_map.sparse[j][point];
    }
}
