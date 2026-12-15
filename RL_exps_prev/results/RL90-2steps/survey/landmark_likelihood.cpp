// Probability of the observed landmarks and stocks in one generator attempt on a proposed layout.
#include "paths.cpp"

namespace {
constexpr int sides[4][2]={{9,13},{11,14},{13,17},{15,18}};
constexpr int minimums[]={28,38,48,58};
constexpr int first_margin[4][2]={{5,8},{3,6},{2,4},{0,2}};
constexpr int second_margin[4][2]={{7,12},{5,9},{3,6},{1,4}};

// Probability a shuffled first-candidate list reaches one specific candidate before the 16-item cutoff.
double reached(const vector<double>& success,int target,int limit) {
    int n=int(success.size()),cap=min(n,limit)-1,others=0;
    vector<double> products(cap+1,0.);products[0]=1.;
    for(int j=0;j<n;j++)if(j!=target){
        others++;
        for(int k=min(others,cap);k>=1;k--)
            products[k]=((others-k)*products[k]+k*(1-success[j])*products[k-1])/others;
    }
    double total=0;
    for(double q:products)total+=q;
    return total/n;
}
}

extern "C" __declspec(dllexport) double landmark_reached(const double* chances,int n,int target,int limit){
    if(n<=0||target<0||target>=n||limit<=0)return -1.;
    return reached(vector<double>(chances,chances+n),target,limit);
}

extern "C" __declspec(dllexport) int landmark_probability(const char* grid,int w,int h,int a,int fuel,int health,double* out){
    fill(out,out+16,0.);
    Board board(grid,w,h);int n=w*h,b=-1;
    vector<int> road,fuels,repairs;
    for(int p=0;p<n;p++)if(board.road(p)){
        road.push_back(p);
        if(grid[p]=='F')fuels.push_back(p);
        if(grid[p]=='R')repairs.push_back(p);
        if(grid[p]=='B')b=p;
    }
    if(fuels.size()!=2||repairs.size()!=2||b<0||!board.road(a))return 0;
    array<int,4> sites{fuels[0],fuels[1],repairs[0],repairs[1]};
    auto ds=board.dist(a),dg=board.dist(b);int direct=ds[b];
    vector<bool> extra(n,false);int extras=0;
    vector<int> firsts;
    for(int p:road){
        if(p!=a&&p!=b&&ds[p]>=4&&ds[p]+dg[p]>direct){extra[p]=true;extras++;}
        if(ds[p]>=4&&ds[p]<=min(27,direct/2)&&ds[p]+dg[p]>=direct+2)firsts.push_back(p);
    }
    if(extras<3||firsts.empty())return 1;
    // Independent of tier. Reuse distances for all four possible levels.
    vector<vector<int>> legs;
    for(int p:firsts)legs.push_back(board.dist(p));
    for(int t=0;t<4;t++){
        if(min(w/2,h/2)<sides[t][0]||max(w/2,h/2)>sides[t][1]||direct<minimums[t]||direct>minimums[t]+26)continue;
        int goal_count=0;
        for(int p:road)goal_count+=ds[p]>=minimums[t]&&ds[p]<=minimums[t]+26;
        const int xlo=first_margin[t][0],xhi=first_margin[t][1],ylo=second_margin[t][0],yhi=second_margin[t][1];
        const double draws=(xhi-xlo+1)*(yhi-ylo+1);
        vector<double> success(firsts.size(),0.),marked(firsts.size(),0.);
        for(size_t k=0;k<firsts.size();k++){
            int first=firsts[k],start_leg=ds[first];
            int usable_x=max(0,min(xhi,direct-1-start_leg)-xlo+1);
            if(!usable_x)continue;
            auto it=find(sites.begin(),sites.end(),first);
            int role=int(it-sites.begin());
            for(int y=ylo;y<=yhi;y++){
                int seconds=0,ok=0;
                array<bool,4> allowed{};
                for(int p:road){
                    int d=legs[k][p];
                    if(p==a||p==b||p==first||d<4||d>43||start_leg+d+y>=min(direct,100)||
                       dg[p]+d>99||dg[p]>93||ds[p]+dg[p]<direct)continue;
                    seconds++;
                    if(extras-1-int(extra[p])<2)continue;
                    ok++;
                    for(int j=0;j<4;j++)if(sites[j]==p)allowed[j]=true;
                }
                if(!seconds)continue;
                success[k]+=usable_x*double(ok)/seconds/draws;
                if(role==4)continue;
                int small=role<2?fuel:health,large=role<2?health:fuel;
                int x=small-start_leg;
                if(x<xlo||x>xhi||small>=direct)continue;
                for(int j=0;j<4;j++)if((j<2)!=(role<2)&&allowed[j]&&start_leg+legs[k][sites[j]]+y==large){
                    bool extras_match=true;
                    for(int z=0;z<4;z++)if(z!=role&&z!=j&&!extra[sites[z]])extras_match=false;
                    if(!extras_match)continue;
                    int options=extras-1-int(extra[sites[j]]);
                    marked[k]+=.5/(draws*seconds*options*(options-1));
                    out[8+t]++;
                }
            }
        }
        for(size_t k=0;k<firsts.size();k++)if(marked[k]>0){
            out[t]+=reached(success,int(k),16)*marked[k]/(road.size()*goal_count);
            out[4+t]+=marked[k]/(firsts.size()*road.size()*goal_count);
        }
        // Per-tier sums include P(A|layout) and P(B|A,layout); this term also includes the dimension draw.
        int count=sides[t][1]-sides[t][0]+1;out[12+t]=out[t]/(4*count*count);
    }
    return 1;
}
