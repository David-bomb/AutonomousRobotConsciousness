// Train-only alternative moves from exactly the same physical and observed state.
#include "vector_stage.cpp"
namespace { vector<Driver> reference_states; }
extern "C" __declspec(dllexport) void save_states(){
    reference_states=robots;
}
extern "C" __declspec(dllexport) void branch_states(const int* indices,int n){
    robots.clear();robots.reserve(n);
    for(int i=0;i<n;i++)robots.push_back(reference_states.at(indices[i]));
}
extern "C" __declspec(dllexport) void keep_states(const int* indices,int n){
    vector<Driver> next;next.reserve(n);
    for(int i=0;i<n;i++)next.push_back(std::move(robots.at(indices[i])));
    robots.swap(next);
}
