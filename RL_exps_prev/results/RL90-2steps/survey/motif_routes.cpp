// Logical consequences of the generator, recomputed on a private scratch board.
#include <algorithm>
#include <array>
#include <functional>
#include <string>
#include <vector>
#include "../departure/lattice.cpp"
namespace {
using std::vector;
bool open(char c){return c!='#'&&c!='?';}
bool bridges(std::string& cells,int w,int h){
    std::string closed=cells;
    complete_lattice(cells.data(),w,h,0,closed.data());
    if(closed==cells)return false;
    cells.swap(closed);
    return true;
}
struct Template{vector<int> area;};
bool motifs(std::string& cells,int w,int h){
    int n=w*h;
    vector<Template> rooms;
    vector<vector<int>> cover(n);
    for(int y=3;y<h-3;y+=4)for(int x=3;x<w-3;x+=4)for(int rx:{1,2}){
        Template t;bool ok=true;
        for(int dy=-1;dy<=1;dy++)for(int dx=-rx;dx<=rx;dx++){
            int p=(y+dy)*w+x+dx;t.area.push_back(p);
            if(cells[p]=='#')ok=false;
        }
        if(ok){for(int p:t.area)cover[p].push_back(int(rooms.size()));rooms.push_back(std::move(t));}
    }
    vector<int> loopOpen(n),roomOpen(n),anchors;
    bool loops=true,room=true;
    auto pairs=[&](int p){return std::array<bool,2>{cells[p-1]!='#'&&cells[p+1]!='#',
                                                    cells[p-w]!='#'&&cells[p+w]!='#'};};
    for(int y=2;y<h-1;y+=2)for(int x=2;x<w-1;x+=2){
        int p=y*w+x;if(!open(cells[p]))continue;
        anchors.push_back(p);auto ok=pairs(p);
        if(!ok[0]&&!ok[1])loops=false;
        if(cover[p].empty())room=false;
        if(ok[0]!=ok[1]){int offset=ok[0]?1:w;loopOpen[p-offset]=loopOpen[p+offset]=1;}
        if(!cover[p].empty())for(int q:rooms[cover[p][0]].area){
            bool sure=true;
            for(int r:cover[p])if(std::find(rooms[r].area.begin(),rooms[r].area.end(),q)==rooms[r].area.end()){sure=false;break;}
            if(sure)roomOpen[q]=1;
        }
    }
    if(!loops&&!room&&!anchors.empty())return false;
    bool changed=false;
    for(int p=0;p<n;p++)if(cells[p]=='?'){
        if(!anchors.empty()&&(!loops||loopOpen[p])&&(!room||roomOpen[p])){cells[p]='.';changed=true;continue;}
        int x=p%w,y=p/w;
        if((x&1)||(y&1))continue;
        auto ok=pairs(p);
        if((!loops||(!ok[0]&&!ok[1]))&&(!room||cover[p].empty())){cells[p]='#';changed=true;}
    }
    return changed;
}
}
extern "C" __declspec(dllexport) int lattice(const char* raw,int w,int h,int goal,char* output){
    if(!(w&1)||!(h&1)||w<5||h<5)return -1;
    std::string map(raw,w*h);
    for(int p=0;p<w*h;p++){
        int x=p%w,y=p/w;
        if(!x||!y||x==w-1||y==h-1){if(open(map[p]))return -2;map[p]='#';}
        else if((x&1)&&(y&1)){if(map[p]=='#')return -3;if(map[p]=='?')map[p]='.';}
    }
    if(map[goal]=='#')return -4;
    map[goal]='B';
    for(int it=0;it<w*h;it++){
        bool changed=bridges(map,w,h);
        if(motifs(map,w,h))changed=true;
        if(!changed){std::copy(map.begin(),map.end(),output);return it+1;}
    }
    return -5;
}
extern "C" __declspec(dllexport) void lattice_ranges(const char* grid,int w,int h,const int* sites,short* fields){
    constexpr int dx[]={0,1,0,-1,1,1,-1,-1},dy[]={-1,0,1,0,-1,1,1,-1};
    int n=w*h;std::vector<int> queue(n);
    for(int k=0;k<5;k++){
        short* d=fields+k*n;std::fill(d,d+n,12000);
        int head=0,tail=0;queue[tail++]=sites[k];d[sites[k]]=0;
        while(head<tail){
            int p=queue[head++];
            for(int a=0;a<8;a++){
                int side1=p+dx[a],side2=p+w*dy[a],q=side2+dx[a];
                if(d[q]==12000&&open(grid[q])&&open(grid[side1])&&open(grid[side2])){
                    d[q]=d[p]+1;queue[tail++]=q;
                }
            }
        }
    }
}
