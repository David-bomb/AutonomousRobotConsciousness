#pragma once
namespace {
struct FuelRequired {
    const ServiceCapacity& all;
    array<array<int,2>,2> need;
    FuelRequired(const ServiceCapacity& base):all(base){
        for(auto& row:need)row={inf,inf};
        bool changed=true;
        while(changed){
            changed=false;
            for(int i=2;i<4;i++)for(int phase=0;phase<2;phase++){
                int best=need[i-2][phase];
                for(int j=0;j<4;j++)for(int parity=0;parity<2;parity++){
                    int d=all.legs[j][all.sites[i]][parity];
                    if(d==inf || (d+phase+1)/2>all.capacity)continue;
                    int next=(phase+d)%2,required=inf;
                    if(j<2){
                        if(all.capacity-(d+phase)/2>=all.need[j][next])required=d;
                    }else required=d+need[j-2][next];
                    if(required<=all.capacity)best=min(best,max(1,required));
                }
                if(best<need[i-2][phase]){need[i-2][phase]=best;changed=true;}
            }
        }
    }
    bool feasible(int p,int fuel,int health,int phase)const{
        if(min(fuel,health)<=0 || p==all.sites[4])return false;
        for(int j=0;j<4;j++)for(int parity=0;parity<2;parity++){
            int d=all.legs[j][p][parity];if(d>min(fuel,2*health-phase))continue;
            int next=(d+phase)%2;
            if(j<2 && health-(phase+d)/2>=all.need[j][next])return true;
            if(j>=2 && fuel-d>=need[j-2][next])return true;
        }
        return false;
    }
    bool after(int p,int a,int fuel,int health,int phase)const{
        if(min(fuel,health)<=0||p==all.sites[4])return false;
        int q=all.board.known[p][a];bool moved=q>=0;
        if(!moved){if(!all.waiting)return false;q=p;}
        int j=all.marks[q];
        if(moved && j>=0 && j<2)return all.feasible(q,all.capacity,health-phase,1-phase);
        int hp=moved && j>=2 && j<4?all.capacity:health-phase;
        return feasible(q,fuel-1,hp,1-phase);
    }
};
}
