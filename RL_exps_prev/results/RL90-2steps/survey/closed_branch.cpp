// Identify known components with no goal, service or new observation after removing each possible current cell.
#include "paths.cpp"
namespace {
struct Cuts {
    const Board& b;
    vector<int> enter,leave,low,sub,root,target;
    vector<vector<int>> children;
    int clock=0;
    Cuts(const Board& graph,const char* raw,int goal):b(graph),enter(b.w*b.h,-1),leave(enter),low(enter),sub(enter),root(enter),target(enter),children(enter.size()){
        for(int p=0;p<b.w*b.h;p++)if(b.road(p)){
            target[p]=b.m[p]=='F'||b.m[p]=='R'||p==goal;
            for(int dy=-1;dy<=1;dy++)for(int dx=-1;dx<=1;dx++)target[p]|=raw[p+dx+dy*b.w]=='?';
        }
        for(int p=0;p<b.w*b.h;p++)if(b.road(p)&&enter[p]<0)dfs(p,-1,p);
    }
    void dfs(int p,int parent,int component){
        enter[p]=low[p]=clock++;root[p]=component;sub[p]=target[p];
        for(int q:b.known[p])if(q>=0&&q!=parent){
            if(enter[q]<0){children[p].push_back(q);dfs(q,p,component);sub[p]+=sub[q];low[p]=min(low[p],low[q]);}
            else low[p]=min(low[p],enter[q]);
        }
        leave[p]=clock;
    }
    unsigned mask(int p,int goal)const{
        if(!b.road(p)||b.m[p]=='F'||b.m[p]=='R'||p==goal)return 0;
        int rest=sub[root[p]]-target[p];
        for(int c:children[p])if(low[c]>=enter[p])rest-=sub[c];
        unsigned closed=0;bool other=false;
        for(int a=0;a<8;a++){
            int q=b.known[p][a];if(q<0)continue;
            int count=rest;
            for(int c:children[p])if(low[c]>=enter[p]&&enter[c]<=enter[q]&&enter[q]<leave[c]){count=sub[c];break;}
            if(count==0)closed|=1u<<a;else other=true;
        }
        return other?closed:0;
    }
};
}
extern "C" __declspec(dllexport) int closed_branches(const char* mem,int w,int h,int goal,unsigned char* out){
    if(w<3||h<3||goal<0||goal>=w*h)return 0;
    vector<char> known(mem,mem+w*h);known[goal]='B';
    Board b(known.data(),w,h);Cuts cut(b,mem,goal);
    for(int p=0;p<w*h;p++)out[p]=(unsigned char)cut.mask(p,goal);
    return 1;
}
