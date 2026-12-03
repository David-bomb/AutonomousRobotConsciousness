// Connected odd/odd lattice is a train-family prior. Unknown bridges of the
// maximal still-possible lattice graph occur in every connected completion.
#include <algorithm>
#include <functional>
#include <numeric>
#include <vector>
using namespace std;
extern "C" __declspec(dllexport) void complete_lattice(const char* map,int w,int h,int tree,char* out){
    int n=w*h;
    copy(map,map+n,out);
    vector<vector<pair<int,int>>> next(n);
    vector<int> parent(n,-1);
    function<int(int)> root=[&](int i){return parent[i]<0?i:parent[i]=root(parent[i]);};
    bool cycle=false;
    for(int y=1;y<h-1;y++)for(int x=1;x<w-1;x++){
        int p=y*w+x;char c=map[p];
        if((x&1)&&(y&1)){
            if(c=='?')out[p]='.';
        }else if(c!='#'&&c!='?'){
            if((x&1)==(y&1)){cycle=true;continue;}
            int delta=(x&1)?w:1,a=root(p-delta),b=root(p+delta);
            if(a==b)cycle=true;
            else parent[a]=b;
        }
    }
    // The optional tree prior can only remove an edge in an already connected known component.
    for(int y=1;y<h-1;y++)for(int x=1;x<w-1;x++){
        if((x&1)==(y&1))continue;
        int p=y*w+x;char c=map[p];
        if(c=='#')continue;
        int delta=(x&1)?w:1,a=p-delta,b=p+delta;
        if(tree&&!cycle&&c=='?'&&root(a)==root(b)){out[p]='#';continue;}
        next[a].emplace_back(b,p);next[b].emplace_back(a,p);
    }
    int tick=0; vector<int> seen(n,-1),low(n);
    function<void(int,int)> dfs=[&](int p,int before){
        low[p]=seen[p]=tick++;
        for(auto [q,wall]:next[p]){
            if(q==before)continue;
            if(seen[q]>=0)low[p]=min(low[p],seen[q]);
            else{
                dfs(q,p);low[p]=min(low[p],low[q]);
                if(low[q]>seen[p] && out[wall]=='?')out[wall]='.';
            }
        }
    };
    for(int y=1;y<h-1;y+=2)for(int x=1;x<w-1;x+=2){
        int p=y*w+x;if(seen[p]<0)dfs(p,-1);
    }
    if(tree&&!cycle)for(int y=2;y<h-1;y+=2)for(int x=2;x<w-1;x+=2)
        if(out[w*y+x]=='?')out[w*y+x]='#';
}
