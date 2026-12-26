// Public-board nonbacktracking sum-product. Only the observed board enters this function.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif

namespace {
const int X[]={0,1,0,-1,1,1,-1,-1}, Y[]={-1,0,1,0,-1,1,1,-1};
const int REV[]={2,3,0,1,6,7,4,5}, INF=10000;
using D8=std::array<double,8>;
using I8=std::array<int,8>;

std::vector<int> known_dist(int source,const std::vector<I8>& nb,const std::vector<I8>& known){
    int n=(int)nb.size();std::vector<int> d(n,INF),q;
    if(source<0)return d;
    d[source]=0;q.push_back(source);
    for(size_t i=0;i<q.size();++i){
        int p=q[i];
        for(int a=0;a<8;++a)if(known[p][a]){
            int k=nb[p][a];if(d[k]==INF){d[k]=d[p]+1;q.push_back(k);}
        }
    }
    return d;
}
}

extern "C" API int gauge_message(const char* board,int w,int h,int cx,int cy,int last,int moved,
                                 const int* sensor,const int* previous,const double* theta,double* result){
    if(w<3||h<3||w*h>16384||cx<0||cy<0||cx>=w||cy>=h)return -1;
    int n=w*h,source=cy*w+cx;
    std::vector<I8> nb(n),known(n);std::vector<D8> weights(n);
    std::array<std::vector<int>,2> sites;
    double wt[7];for(int j=0;j<7;++j)wt[j]=std::exp(theta[j]);
    auto open=[&](int x,int y){return x>0&&y>0&&x<w-1&&y<h-1&&board[y*w+x]!='#';};
    for(int y=1;y<h-1;++y)for(int x=1;x<w-1;++x){
        int p=y*w+x;if(!open(x,y))continue;
        char pc=board[p];if(pc=='F'||pc=='R')sites[pc=='R'].push_back(p);
        for(int a=0;a<8;++a){
            int xx=x+X[a],yy=y+Y[a];bool diag=a>=4;
            if(!open(xx,yy)||!open(xx,y)||!open(x,yy))continue;
            int q=yy*w+xx;bool u=board[q]=='?',s1=diag&&board[y*w+xx]=='?',s2=diag&&board[yy*w+x]=='?';
            nb[p][a]=q;known[p][a]=!u&&!s1&&!s2&&pc!='?';
            // Edge probability factors are shared across positions and both service types.
            double z=diag?wt[0]:1.0;
            if(u)z*=wt[(xx%2)+(yy%2)+1];
            if(s1)z*=wt[4];if(s2)z*=wt[4];
            if(u&&pc=='?')z*=wt[5];
            if(u&&diag)z*=wt[6];
            weights[p][a]=z*.25;
        }
    }
    int prior=source;
    if(last<0)prior=-1;
    else if(moved)prior=(cy-Y[last])*w+cx-X[last];
    if(prior>=n||prior< -1)return -2;
    auto dc=known_dist(source,nb,known),dp=known_dist(prior,nb,known);
    std::fill(result,result+16,0.0);
    for(int t=0;t<2;++t){
        int d=sensor[t];if(d<1||d>32||sites[t].empty())continue;
        std::vector<int> near(n,INF);
        for(int p=0;p<n;++p)for(int s:sites[t])
            near[p]=std::min(near[p],std::max(std::abs(p%w-s%w),std::abs(p/w-s/w)));
        std::vector<D8> prev(n),next(n);
        std::vector<double> total(n,0),sum(n,0);
        std::vector<int> before(n,-1),stamp(n,-1);
        for(int s:sites[t]){total[s]=1;before[s]=0;}
        for(int k=1;k<=d;++k){
            int radius=d-k;
            for(int y=std::max(1,cy-radius);y<=std::min(h-2,cy+radius);++y)
                for(int x=std::max(1,cx-radius);x<=std::min(w-2,cx+radius);++x){
                    int p=y*w+x;if(near[p]>k||near[p]==0||board[p]=='#'||dc[p]+k<d||
                       (previous[t]>=0&&dp[p]+k<previous[t]))continue;
                    double acc=0;
                    for(int a=0;a<8;++a){
                        int q=nb[p][a];
                        double val=0;
                        if(q&&before[q]==k-1){
                            double rem=total[q]-prev[q][REV[a]];
                            if(k>1&&rem<1e-12*total[q]){
                                rem=0;for(int other=0;other<8;++other)if(other!=REV[a])rem+=prev[q][other];
                            }
                            val=weights[p][a]*rem;
                        }
                        next[p][a]=val;acc+=val;
                    }
                    if(acc>0){stamp[p]=k;sum[p]=acc;}
                }
            prev.swap(next);total.swap(sum);before.swap(stamp);
        }
        if(before[source]==d)for(int a=0;a<8;++a)result[t*8+a]=prev[source][a];
    }
    return 0;
}
