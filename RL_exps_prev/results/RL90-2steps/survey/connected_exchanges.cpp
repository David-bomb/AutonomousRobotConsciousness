// Train-only conditional edge walks with a paired single-exchange control.
#include "twin_trees.cpp"
#include <cstdlib>

namespace {
bool propose(Tree& tree,const char* memory,const vector<int>& edges,int pos,std::mt19937& rng,int& hole,int& wall){
    // Rejection from the fixed set of all hidden lattice edges avoids recalculating the set of walls.
    hole=-1;
    for(int i=0;i<40;i++){
        int q=edges[rng()%edges.size()];if(tree.grid[q]!='#')continue;
        if(i<20 && std::abs(q%tree.w-pos%tree.w)+std::abs(q/tree.w-pos/tree.w)>14)continue;
        hole=q;break;
    }
    if(hole<0)return false;
    int s=(hole%tree.w)&1?tree.w:1;
    int u=hole-s,v=hole+s;vector<int> parent;
    auto depth=tree.distance(u,&parent);if(depth[v]==far)return false;
    vector<int> choices;
    for(int p=v;p!=u;p=parent[p])if(memory[p]=='?' && tree.grid[p]=='.' && (p%tree.w+p/tree.w)%2)
        choices.push_back(p);
    if(choices.empty())return false;
    wall=choices[rng()%choices.size()];tree.grid[hole]='.';tree.grid[wall]='#';
    return true;
}
}

extern "C" __declspec(dllexport) int walk_exchanges(const char* board,const char* memory,int w,int h,int fuel,int hp,
        const int* anchors,int count,int attempts,unsigned seed,int chained,char* layouts,int* stats){
    Tree tree(board,w,h);std::fill(stats,stats+6,0);
    if(!tree.pure())return 0;
    vector<int> edges;
    for(int y=1;y<h-1;y++)for(int x=1;x<w-1;x++)if(((x+y)%2) && memory[y*w+x]=='?')edges.push_back(y*w+x);
    if(edges.empty())return 0;
    int pos=anchors[3*(count-1)];auto original=tree.fields();std::mt19937 rng(seed);
    if(!tree.certificate(original,fuel,hp))return -1;
    int top=-1;std::string best,last,base=tree.grid;
    for(int t=0;t<attempts;t++){
        stats[0]++;int hole,wall;
        if(!propose(tree,memory,edges,pos,rng,hole,wall))continue;
        auto fields=tree.fields();stats[1]++;
        bool same=true;
        for(int j=0;j<count && same;j++)for(int s=0;s<2;s++)
            if(tree.reading(fields,anchors[3*j],s)!=anchors[3*j+1+s])same=false;
        stats[2]+=same;
        bool ok=same && tree.certificate(fields,fuel,hp);
        if(ok){
            stats[3]++;int gap=0;
            for(int d:tree.shift)if(tree.grid[pos+d]!='#')for(int s=0;s<2;s++)
                gap+=tree.reading(fields,pos+d,s)!=tree.reading(original,pos+d,s);
            if(gap)stats[4]++;
            if(tree.grid!=base){
                last=tree.grid;
                if(gap>top){top=gap;best=tree.grid;}
            }
        }
        if(!ok || !chained){tree.grid[hole]='#';tree.grid[wall]='.';}
    }
    if(last.empty())return 0;
    std::copy(last.begin(),last.end(),layouts);
    if(best==last)return 1;
    std::copy(best.begin(),best.end(),layouts+w*h);stats[5]=top;
    return 2;
}
