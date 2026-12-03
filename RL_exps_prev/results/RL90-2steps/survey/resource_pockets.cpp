// A candidate action must return through its source to reach any service or goal.
#include "closed_branch.cpp"
extern "C" __declspec(dllexport) int resource_pockets(const char* mem,int w,int h,int goal,unsigned char* out){
    if(w<3||h<3||goal<0||goal>=w*h)return 0;
    vector<char> grid(mem,mem+w*h);
    for(int p=0;p<w*h;p++){
        if(p%w==0||p%w==w-1||p/w==0||p/w==h-1)grid[p]='#';
        else if(grid[p]=='?')grid[p]='.';
    }
    grid[goal]='B';
    Board b(grid.data(),w,h);Cuts cut(b,grid.data(),goal);
    for(int p=0;p<w*h;p++)out[p]=(unsigned char)cut.mask(p,goal);
    return 1;
}
