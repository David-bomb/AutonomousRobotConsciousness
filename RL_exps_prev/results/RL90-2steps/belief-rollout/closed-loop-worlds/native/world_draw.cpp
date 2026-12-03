#include "capacity_worlds.cpp"
#include "draw_generated.inc"

namespace {
struct TailSolver {
    vector<char> grid;
    Board board;
    array<int,5> sites{};
    ServiceCapacity solver;
    static array<int,5> locate(const vector<char>& m){
        array<int,5> s{};int f=0,r=2;
        for(size_t i=0;i<m.size();i++){if(m[i]=='F')s[f++]=int(i);if(m[i]=='R')s[r++]=int(i);if(m[i]=='B')s[4]=int(i);}
        return s;
    }
    TailSolver(const char* m,int w,int h):grid(m,m+w*h),board(grid.data(),w,h),sites(locate(grid)),solver(board,sites,true){}
};
}
extern "C" __declspec(dllexport) void* open_tail(const char* m,int w,int h){return new TailSolver(m,w,h);}
extern "C" __declspec(dllexport) int tail(void* h,int p,int f,int hp,int phase){return static_cast<TailSolver*>(h)->solver.feasible(p,f,hp,phase);}
extern "C" __declspec(dllexport) void close_tail(void* h){delete static_cast<TailSolver*>(h);}
