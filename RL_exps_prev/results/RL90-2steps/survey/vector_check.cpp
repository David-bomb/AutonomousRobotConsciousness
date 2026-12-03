// Read-only train replay instrumentation for validating a saved counterfactual rollout.
#include "vector_branches.cpp"
extern "C" __declspec(dllexport) int vector_world(int row){return robots.at(row).world;}
extern "C" __declspec(dllexport) void audit_trace(int enabled){audit_enabled=enabled!=0;}
