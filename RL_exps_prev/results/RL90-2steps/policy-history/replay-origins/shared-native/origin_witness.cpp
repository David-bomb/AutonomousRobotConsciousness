// Invert the published generator on a proposed maze using only present memory and stocks.
#include "conditioned_trees.cpp"

namespace {
struct OriginEvidence {
    int w,h,pos,goal,fuel,health;
    array<int,5> site{};
    vector<int> centres,earliest;
    bool possible_repair=false;

    OriginEvidence(const char* mem,int width,int height,int p,int g,int f,int hp)
    :w(width),h(height),pos(p),goal(g),fuel(f),health(hp),earliest(w*h,9999) {
        vector<char> visited(w*h,'#');
        for(int y=1;y<h-1;y++)for(int x=1;x<w-1;x++) {
            int q=y*w+x;
            if(mem[q]=='#'||mem[q]=='?')continue;
            bool complete=true;
            for(int dy=-1;dy<=1;dy++)for(int dx=-1;dx<=1;dx++)if(mem[q+dy*w+dx]=='?')complete=false;
            if(complete){visited[q]='.';centres.push_back(q);}
        }
        // Diagonal clearance requires observed road tiles, but their own windows need not have been seen.
        vector<int> todo{pos};earliest[pos]=0;
        for(size_t k=0;k<todo.size();k++) {
            int q=todo[k];
            for(int dy=-1;dy<=1;dy++)for(int dx=-1;dx<=1;dx++){
                int v=q+dy*w+dx;
                if(visited[v]=='#'||earliest[v]!=9999)continue;
                if(dx&&dy&&(mem[q+dx]=='#'||mem[q+dy*w]=='#'||mem[q+dx]=='?'||mem[q+dy*w]=='?'))continue;
                earliest[v]=earliest[q]+1;todo.push_back(v);
            }
        }
        int fi=0,ri=2;site[4]=goal;
        for(int q=0;q<w*h;q++){
            if(mem[q]=='F'&&fi<2)site[fi++]=q;
            if(mem[q]=='R'&&ri<4){site[ri++]=q;if(earliest[q]<=2*(100-health)+1)possible_repair=true;}
        }
        // Every newly known ordinary tile required at least one actual scanning centre.
        // Triangle inequality bounds the full prefix through a centre within one king move of that tile.
        int witnesses=0;
        for(int q=0;q<w*h;q++)if(mem[q]!='?'&&mem[q]!='R'&&mem[q]!='F')witnesses++;
        // Initial window reveals at most 9 new cells, each subsequent window at most 5.
        int area_min=max(0,(witnesses-9+4)/5);
        for(int a:centres)earliest[a]=max(earliest[a],area_min);
    }

    int matches(const vector<char>& grid,int restrict_origin=-1,int restrict_time=-1)const {
        Board full(grid.data(),w,h);
        array<vector<int>,5> d;
        for(int i=0;i<5;i++)d[i]=full.dist(site[i]);
        const int size[4][2]={{9,13},{11,14},{13,17},{15,18}};
        const int lo[]={28,38,48,58},m1[][2]={{5,8},{3,6},{2,4},{0,2}},
                  m2[][2]={{7,12},{5,9},{3,6},{1,4}};
        int total=0;
        for(int a:centres){
            if((restrict_origin>=0&&a!=restrict_origin)||earliest[a]>99||find(site.begin(),site.end(),a)!=site.end())continue;
            int direct=d[4][a];
            for(int level=0;level<4;level++){
                if(min(w/2,h/2)<size[level][0]||max(w/2,h/2)>size[level][1]||direct<lo[level]||direct>lo[level]+26)continue;
                for(int i=0;i<4;i++)for(int j=0;j<4;j++){
                    if((i<2)==(j<2))continue;
                    int first=d[i][a],leg=d[i][site[j]],end=d[4][site[j]];
                    if(first<4||first>min(27,direct/2)||first+d[4][site[i]]<direct+2||
                       leg<4||leg>43||end>93||end+leg>99)continue;
                    bool extras=true;
                    for(int k=0;k<4;k++)if(k!=i&&k!=j && (d[k][a]<4||d[k][a]+d[4][site[k]]<=direct))extras=false;
                    if(!extras)continue;
                    for(int x=m1[level][0];x<=m1[level][1];x++)for(int y=m2[level][0];y<=m2[level][1];y++){
                        int small=first+x,big=first+leg+y;
                        if(small>=direct||big>=min(100,direct))continue;
                        int f0=i<2?small:big,h0=i<2?big:small,t=f0-fuel;
                        if(t<earliest[a]||(restrict_time>=0&&t!=restrict_time))continue;
                        if(h0-t/2!=health && !possible_repair)continue;
                        total++;
                    }
                }
            }
        }
        return total;
    }
};
}

extern "C" __declspec(dllexport) int origin_test(const char* mem,const char* full,int w,int h,
        int p,int goal,int fuel,int hp,int origin,int t) {
    OriginEvidence evidence(mem,w,h,p,goal,fuel,hp);
    return evidence.matches(vector<char>(full,full+w*h),origin,t);
}
