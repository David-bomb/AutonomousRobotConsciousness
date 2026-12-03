// A true F/R reading forbids every shorter path. At least one unrevealed
// support cell of any such optimistic path must be a wall in the real maze.
#include "../fuelreturn/survival.cpp"
#include <cstdint>

namespace {
struct RangeProof {
    int w,h,pos,prev,goal,fuel,health;
    array<int,4> reading;
    int budget,depth_limit,max_cut,visited=0,contradictions=0;

    int optimistic_mask(const string& map) const {
        int values[48]={};
        admissible(map.c_str(),w,h,pos,prev,goal,fuel,health,reading[0],reading[1],reading[2],reading[3],values);
        int mask=0;
        for(int a=0;a<8;a++)if(values[6*a+1])mask|=1<<a;
        return mask;
    }

    bool find_cut(const string& map,vector<int>& best) const {
        int origins[]={pos,prev};
        for(int j=0;j<2;j++) {
            int start=origins[j];
            if(start<0)continue;
            vector<int> distance(w*h,INF),unknown(w*h,INF),parent(w*h,-1),queue{start};
            distance[start]=unknown[start]=0;
            int longest=max(reading[2*j],reading[2*j+1]);
            for(size_t n=0;n<queue.size();n++) {
                int p=queue[n],x=p%w,y=p/w;
                if(distance[p]>=longest)continue;
                for(int a=0;a<8;a++) {
                    int X=x+dx[a],Y=y+dy[a];
                    if(X<=0||Y<=0||X>=w-1||Y>=h-1)continue;
                    int q=Y*w+X,side1=y*w+X,side2=Y*w+x;
                    if(map[q]=='#'||map[side1]=='#'||map[side2]=='#')continue;
                    int cost=unknown[p]+(map[q]=='?'&&q!=goal);
                    if(dx[a]&&dy[a])cost+=(map[side1]=='?'&&side1!=goal)+(map[side2]=='?'&&side2!=goal);
                    if(distance[p]+1>distance[q]||(distance[p]+1==distance[q]&&cost>=unknown[q]))continue;
                    if(distance[q]==INF)queue.push_back(q);
                    distance[q]=distance[p]+1;unknown[q]=cost;parent[q]=p;
                }
            }
            for(int k=0;k<2;k++) {
                if(reading[2*j+k]<0)continue;
                char kind=k?'R':'F';
                int nearest=INF;
                for(int q=0;q<w*h;q++)if(map[q]==kind)nearest=min(nearest,distance[q]);
                if(nearest>reading[2*j+k])return false;
                for(int q=0;q<w*h;q++)if(map[q]==kind&&distance[q]<reading[2*j+k]) {
                    vector<int> blockers;
                    for(int u=q;u!=start;u=parent[u]) {
                        int v=parent[u];
                        if(map[u]=='?'&&u!=goal)blockers.push_back(u);
                        if(u/w!=v/w&&u%w!=v%w) {
                            for(int s:{u/w*w+v%w,v/w*w+u%w})
                                if(map[s]=='?'&&s!=goal)blockers.push_back(s);
                        }
                    }
                    sort(blockers.begin(),blockers.end());
                    blockers.erase(unique(blockers.begin(),blockers.end()),blockers.end());
                    if(blockers.empty())return false;
                    if(best.empty()||blockers.size()<best.size())best=blockers;
                }
            }
        }
        return true;
    }

    int solve(string& map,int depth,int wanted) {
        if(visited>=budget)return wanted;
        visited++;
        int root=optimistic_mask(map)&wanted;
        if(!root)return 0;
        vector<int> cut;
        if(!find_cut(map,cut)){contradictions++;return 0;}
        if(cut.empty()||depth==depth_limit||int(cut.size())>max_cut)return root;
        int possible=0;
        for(int p:cut) {
            map[p]='#';
            possible|=solve(map,depth+1,root&~possible);
            map[p]='?';
            if(possible==root)break;
        }
        return possible;
    }
};
}

extern "C" __declspec(dllexport) void range_proof(const char* board,int w,int h,int pos,int prev,int goal,
        int f,int hp,int fd,int rd,int pf,int pr,int budget,int depth,int max_cut,int wanted,int* out) {
    RangeProof test{w,h,pos,prev,goal,f,hp,{fd,rd,pf,pr},budget,depth,max_cut};
    string map(board);
    out[0]=test.solve(map,0,wanted);
    out[1]=test.visited;
    out[2]=test.contradictions;
}
