// Conservative possibilities for the next two gauges on the public partial map.
#include "fuel_walks.cpp"
#include <string>

namespace {
bool exact_candidate(const Edges& graph, const vector<int>& target_lower,
                     const vector<int>& target_upper, const vector<int>& known_from_next,
                     const array<vector<int>,2>& from_anchor, const array<int,2>& readings,
                     int start, int k) {
    if (k < target_lower[start] || k > target_upper[start]) return false;
    for (int j=0;j<2;++j)
        if (readings[j]>=0 && abs(readings[j]-k)>from_anchor[j][start]) return false;
    if (k==0 || k>36) return true;
    // A real shortest path never immediately reverses. All its subpaths are shortest.
    vector<unsigned char> here(graph.size()), next(graph.size());
    vector<int> active{start}, future;
    here[start]=255;
    for (int depth=1;depth<=k;++depth) {
        const int rem=k-depth;
        future.clear();
        for (int p:active) {
            for (int a=0;a<8;++a) {
                int q=graph[p][a];
                if (q<0 || (here[p] & ~(1<<reverse_dir[a]))==0) continue;
                if (target_lower[q]>rem || target_upper[q]<rem || known_from_next[q]<depth) continue;
                bool compatible=true;
                for (int j=0;j<2;++j)
                    if (readings[j]>=0 && abs(readings[j]-rem)>from_anchor[j][q]) compatible=false;
                if (!compatible) continue;
                if (!rem) return true;
                if (!next[q]) future.push_back(q);
                next[q] |= 1<<a;
            }
        }
        for (int p:active) here[p]=0;
        active.swap(future);here.swap(next);
        if (active.empty()) return false;
    }
    return false;
}
}

extern "C" __declspec(dllexport) int next_readings(const char* input,int w,int h,int pos,int prev,
                                int target,int goal,int fd,int rd,int pf,int pr,int* result) {
    std::string tiles(input,w*h);
    tiles[goal]='B';
    auto known=edges(tiles.c_str(),w,h,false,false);
    auto optimistic=edges(tiles.c_str(),w,h,true,false);
    auto from_next=distance(known,{target});
    array<vector<int>,2> anchors={distance(known,{pos}),distance(known,{prev})};
    vector<int> sites[2];
    for (int p=0;p<w*h;++p) {
        if (tiles[p]=='F') sites[0].push_back(p);
        if (tiles[p]=='R') sites[1].push_back(p);
    }
    if (sites[0].size()!=2 || sites[1].size()!=2) return 0;
    for (int j=0;j<2;++j) {
        auto lower=distance(optimistic,sites[j]);
        auto upper=distance(known,sites[j]);
        array<int,2> readings={j?rd:fd,j?pr:pf};
        int mask=0;
        for (int delta=-1;delta<=1;++delta)
            if (exact_candidate(optimistic,lower,upper,from_next,anchors,readings,target,readings[0]+delta))
                mask |= 1<<(delta+1);
        result[j]=mask;
    }
    result[2]=distance(optimistic,{goal})[target];
    return 1;
}
