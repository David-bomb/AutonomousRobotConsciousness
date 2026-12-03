// Keep the frozen phase planner and change only which unknown cells motivate an observation.
#include "../departure/phase.cpp"
#include <unordered_set>

extern "C" __declspec(dllexport) int frontier_cells(const char* raw,int w,int h,int pos,int goal,unsigned char* classes){
    const int n=w*h;
    auto open=[&](int p){return p%w>0 && p%w<w-1 && p/w>0 && p/w<h-1 && raw[p]!='#';};
    auto edges=[&](int p,bool known,auto visit){
        int x=p%w,y=p/w;
        for(int k=0;k<8;k++){
            int ax=x+dx[k],ay=y+dy[k],v=ax+ay*w,i=ax+y*w,j=x+ay*w;
            if(!open(v)||!open(i)||!open(j))continue;
            if(known && (raw[v]=='?'||raw[i]=='?'||raw[j]=='?'))continue;
            visit(v);
        }
    };
    vector<int> mark(n,0),queue{pos};mark[pos]=-1;fill(classes,classes+n,0);
    for(size_t k=0;k<queue.size();k++)edges(queue[k],true,[&](int v){if(mark[v]==0){mark[v]=-1;queue.push_back(v);}});
    if(mark[goal]<0){
        for(int p=0;p<n;p++)if(open(p)&&raw[p]=='?')classes[p]=3;
        return 1;
    }
    int id=0;
    for(int p=0;p<n;p++)if(open(p)&&mark[p]==0){
        id++;queue.assign(1,p);mark[p]=id;
        bool target=false;unordered_set<int> portals;
        for(size_t k=0;k<queue.size();k++){
            int u=queue[k];target|=(u==goal||raw[u]=='F'||raw[u]=='R');
            edges(u,false,[&](int v){
                if(mark[v]<0)portals.insert(v);
                else if(mark[v]==0){mark[v]=id;queue.push_back(v);}
            });
        }
        unsigned char bits=(target||portals.size()!=1 ? 1:0)|(target?2:0);
        for(int v:queue)if(raw[v]=='?')classes[v]=bits;
    }
    return 0;
}

extern "C" __declspec(dllexport) int frontier_survey(const char* map,int w,int h,int pos,int goal,int fuel,int health,
        const unsigned char* classes,int mode,double* values,int* state){
    static unique_ptr<Board> board;
    if(!board||board->map!=map||board->w!=w||board->h!=h||board->sites[0]!=goal)board=make_unique<Board>(map,w,h,goal);
    Field original,kept;
    if(mode){
        for(int p:board->fringe){
            bool usable=false;
            for(int k=0;k<8&&!usable;k++){
                int x=p%w+dx[k],y=p/w+dy[k];
                if(x>0&&x<w-1&&y>0&&y<h-1)
                    usable=(classes[x+y*w]&mode) && map[x+y*w]=='?';
            }
            if(usable)kept.push_back(p);
        }
        original.swap(board->fringe);board->fringe.swap(kept);
    }
    compute(*board,pos,fuel,2*health-1,values,state);
    int retained=int(board->fringe.size());
    if(mode)board->fringe.swap(original);
    return retained;
}
