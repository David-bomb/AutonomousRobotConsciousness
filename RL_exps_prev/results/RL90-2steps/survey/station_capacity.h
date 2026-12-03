#pragma once
// Board, dx/dy and inf come from the common eight-move grid implementation in paths.cpp.
namespace {
struct ServiceCapacity {
    const Board& board;
    array<int,5> sites;
    vector<int> marks;
    array<vector<array<int,2>>,5> legs;
    array<array<int,2>,4> need;
    bool waiting;
    int capacity;

    bool can_wait(int p)const{
        const auto& legal=board.known[p];
        return waiting && find(legal.begin(),legal.end(),-1)!=legal.end();
    }

    ServiceCapacity(const Board& b,const array<int,5>& landmarks,bool allow_wait,int maximum=100)
    :board(b),sites(landmarks),marks(b.w*b.h,-1),waiting(allow_wait),capacity(maximum){
        for(int i=0;i<5;i++)marks[sites[i]]=i;
        for(int j=0;j<5;j++){
            auto& dist=legs[j];dist.assign(marks.size(),{inf,inf});
            vector<pair<int,int>> queue;
            auto visit=[&](int p,int d){
                if(p>=0 && dist[p][d%2]==inf){dist[p][d%2]=d;queue.push_back({p,d});}
            };
            for(int q:board.known[sites[j]])visit(q,1);
            for(size_t k=0;k<queue.size();k++){
                auto [p,d]=queue[k];
                if(marks[p]>=0)continue;
                for(int q:board.known[p])visit(q,d+1);
                if(can_wait(p))visit(p,d+1);
            }
            // A blocked move at the starting service consumes a turn without re-entering that service.
            for(int p:sites)if(can_wait(p)){
                auto original=dist[p];
                for(int e=0;e<2;e++)dist[p][e]=min(original[e],1+original[1-e]);
            }
        }
        for(auto& row:need)row={inf,inf};
        bool changed=true;
        while(changed){
            changed=false;
            for(int i=0;i<4;i++)for(int phase=0;phase<2;phase++){
                int best=need[i][phase];
                for(int j=0;j<5;j++)for(int parity=0;parity<2;parity++){
                    int d=legs[j][sites[i]][parity];
                    if(d==inf)continue;
                    int spent=(d+phase)/2,alive=(d+phase+1)/2,next=(d+phase)%2;
                    int required=inf;
                    if(i<2 && d<=capacity){
                        if(j==4)required=alive;
                        else if(j<2)required=spent+need[j][next];
                        else if(capacity-d>=need[j][next])required=alive;
                    }else if(i>=2 && alive<=capacity){
                        if(j==4)required=d;
                        else if(j>=2)required=d+need[j][next];
                        else if(capacity-spent>=need[j][next])required=d;
                    }
                    if(required<=capacity)best=min(best,max(1,required));
                }
                if(best<need[i][phase]){need[i][phase]=best;changed=true;}
            }
        }
    }

    bool feasible(int p,int fuel,int health,int phase)const{
        if(p==sites[4])return true;
        if(min(fuel,health)<=0)return false;
        for(int j=0;j<5;j++)for(int parity=0;parity<2;parity++){
            int d=legs[j][p][parity];
            if(d>min(fuel,2*health-phase))continue;
            if(j==4)return true;
            int reserve=j<2?health-(d+phase)/2:fuel-d;
            if(reserve>=need[j][(d+phase)%2])return true;
        }
        return false;
    }

    bool after(int p,int action,int fuel,int health,int phase)const{
        if(p==sites[4]||min(fuel,health)<=0)return false;
        int q=board.known[p][action];
        if(q<0 && !waiting)return false;
        bool moved=q>=0;
        if(!moved)q=p;
        int j=marks[q];
        int f=moved&&j>=0&&j<2?capacity:fuel-1;
        int h=moved&&j>=2&&j<4?capacity:health-phase;
        return feasible(q,f,h,1-phase);
    }
};
}
