// Training only. Exchange hidden tree edges without changing a single past range reading.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {
using std::vector;
constexpr int far=30000;

struct Tree {
    int w,h,n;
    std::array<int,4> shift;
    std::string grid;
    std::array<int,6> marker{};
    Tree(const char* src,int width,int height):w(width),h(height),n(w*h),shift{-w,1,w,-1},grid(src,n){
        int f=0,r=2;
        for(int p=0;p<n;p++){
            if(grid[p]=='F')marker[f++]=p;
            if(grid[p]=='R')marker[r++]=p;
            if(grid[p]=='B')marker[4]=p;
            if(grid[p]=='A')marker[5]=p;
        }
    }
    bool pure() const {
        int edges=0,centres=0;
        for(int y=0;y<h;y++)for(int x=0;x<w;x++){
            bool road=grid[y*w+x]!='#';
            if(!x||!y||x==w-1||y==h-1){if(road)return false;continue;}
            if((x&1)&&(y&1)){if(!road)return false;centres++;}
            else if(!(x&1)&&!(y&1)){if(road)return false;}
            else if(road)edges++;
        }
        return edges==centres-1;
    }
    vector<int> distance(int source,vector<int>* parents=nullptr) const {
        vector<int> dist(n,far),q{source};dist[source]=0;
        if(parents)parents->assign(n,-1);
        for(size_t j=0;j<q.size();j++)
            for(int s:shift){int k=q[j]+s;if(grid[k]=='#'||dist[k]!=far)continue;
                if(parents)(*parents)[k]=q[j];
                dist[k]=dist[q[j]]+1;q.push_back(k);}
        return dist;
    }
    std::array<vector<int>,6> fields() const {
        std::array<vector<int>,6> out;
        for(int i=0;i<6;i++)out[i]=distance(marker[i]);
        return out;
    }
    bool certificate(const std::array<vector<int>,6>& d,int fuel,int health) const {
        const int a=marker[5],b=marker[4],direct=d[4][a];
        const int first=fuel<health?0:1,small=std::min(fuel,health),big=std::max(fuel,health);
        constexpr int sizes[][2]={{9,13},{11,14},{13,17},{15,18}},mind[]={28,38,48,58};
        constexpr int m1[][2]={{5,8},{3,6},{2,4},{0,2}},m2[][2]={{7,12},{5,9},{3,6},{1,4}};
        if(small>=direct||big>=std::min(100,direct))return false;
        for(int i=2*first;i<2*first+2;i++)for(int j=2*(1-first);j<2*(1-first)+2;j++){
            int l=d[i][a],middle=d[j][marker[i]],last=d[4][marker[j]];
            if(l<4||l>std::min(27,direct/2)||l+d[i][b]<direct+2||middle<4||middle>43||
               middle+last>99||last>93)continue;
            bool possible=true;
            for(int k=0;k<4;k++)if(k!=i&&k!=j&&(d[k][a]<4||d[k][a]+d[k][b]<=direct))possible=false;
            if(!possible)continue;
            for(int t=0;t<4;t++)if(w/2>=sizes[t][0]&&w/2<=sizes[t][1]&&h/2>=sizes[t][0]&&h/2<=sizes[t][1]&&
                direct>=mind[t]&&direct<=mind[t]+26&&small-l>=m1[t][0]&&small-l<=m1[t][1]&&
                big-l-middle>=m2[t][0]&&big-l-middle<=m2[t][1])return true;
        }
        return false;
    }
    int reading(const std::array<vector<int>,6>& d,int pos,int kind)const{
        return std::min(d[2*kind][pos],d[2*kind+1][pos]);
    }
};
}

extern "C" __declspec(dllexport) int twin_exchanges(const char* board,const char* memory,int w,int h,int fuel,int health,
        const int* anchors,int count,int attempts,unsigned seed,int* result,int* stats){
    Tree tree(board,w,h);
    std::fill(stats,stats+6,0);
    if(!tree.pure())return 0;
    auto base=tree.fields();if(!tree.certificate(base,fuel,health))return -1;
    int pos=anchors[3*(count-1)];
    for(int k=0;k<count;k++)for(int kind=0;kind<2;kind++)
        if(tree.reading(base,anchors[3*k],kind)!=anchors[3*k+1+kind])return -2;
    vector<int> parents;
    auto depth=tree.distance(pos,&parents);
    vector<int> doors,nearby;
    for(int y=1;y<h-1;y++)for(int x=1;x<w-1;x++){
        int p=y*w+x;
        if(((x+y)&1)&&memory[p]=='?'&&tree.grid[p]=='#'){
            doors.push_back(p);if(std::abs(p%w-pos%w)+std::abs(p/w-pos/w)<=14)nearby.push_back(p);
        }
    }
    if(doors.empty())return 0;
    std::mt19937 rng(seed);std::set<std::pair<int,int>> tried;
    int num=0,normal=0,extra=0;
    for(int t=0;t<attempts&&(normal<8||extra<4);t++){
        const auto& choices=t%3&&nearby.size()?nearby:doors;
        int door=choices[rng()%choices.size()],s=(door%w)&1?w:1;
        int u=door-s,v=door+s;
        vector<int> path;
        while(u!=v){
            int& p=depth[u]>=depth[v]?u:v;
            if(((p%w+p/w)&1)&&memory[p]=='?'&&tree.grid[p]=='.')path.push_back(p);
            if(parents[p]<0)return -3;
            p=parents[p];
        }
        if(path.empty())continue;
        int wall=path[rng()%path.size()];
        if(!tried.emplace(door,wall).second)continue;
        stats[0]++;
        tree.grid[door]='.';tree.grid[wall]='#';
        auto d=tree.fields();
        tree.grid[door]='#';tree.grid[wall]='.';
        bool match=true;
        for(int k=0;k<count&&match;k++)for(int kind=0;kind<2;kind++)
            if(tree.reading(d,anchors[3*k],kind)!=anchors[3*k+1+kind])match=false;
        if(!match)continue;
        stats[1]++;
        if(!tree.certificate(d,fuel,health))continue;
        stats[2]++;
        bool changed=false;
        for(int k=0;k<2;k++)for(int m:tree.shift)if(tree.grid[pos+m]!='#')
            if(tree.reading(base,pos+m,k)!=tree.reading(d,pos+m,k))changed=true;
        stats[3]+=changed;
        if(normal<8){result[3*num+2]=0;normal++;}
        else if(changed&&extra<4){result[3*num+2]=1;extra++;}
        else continue;
        result[3*num]=door;result[3*num+1]=wall;num++;
    }
    stats[4]=normal;stats[5]=extra;return num;
}
