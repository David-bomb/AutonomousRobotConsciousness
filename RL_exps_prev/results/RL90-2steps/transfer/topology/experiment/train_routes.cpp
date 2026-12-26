#include <algorithm>
#include <array>
#include <cstdint>
using namespace std;
// The source grid is supplied only by the offline, explicitly train-only label builder.
extern "C" __declspec(dllexport) void route_fields(const char *grid, int w, int h, const int *sites,
                                                   int16_t *all, int16_t *legs) {
    int n = w * h, offset[] = {-w, 1, w, -1, 1 - w, 1 + w, w - 1, -1 - w};
    array<uint8_t, 1600> mask{}, is_site{};
    for (int i = 0; i < 5; i++)
        is_site[sites[i]] = 1;
    for (int y = 1; y < h - 1; y++)
        for (int x = 1; x < w - 1; x++) {
            int p = y * w + x;
            if (grid[p] == '#')
                continue;
            int m = 0;
            for (int k = 0; k < 4; k++)
                if (grid[p + offset[k]] != '#')
                    m |= 1 << k;
            int sides[] = {3, 6, 12, 9};
            for (int j = 0; j < 4; j++)
                if ((m & sides[j]) == sides[j] && grid[p + offset[j + 4]] != '#')
                    m |= 1 << (j + 4);
            mask[p] = (uint8_t)m;
        }
    array<int, 3300> queue;
    for (int s = 0; s < 5; s++) {
        int src = sites[s], head = 0, tail = 1;
        int16_t *a = all + s * n;
        fill_n(a, n, 16000);
        a[src] = 0;
        queue[0] = src;
        while (head < tail) {
            int p = queue[head++];
            for (int k = 0; k < 8; k++)
                if (mask[p] & (1 << k)) {
                    int z = p + offset[k];
                    if (a[z] == 16000) {
                        a[z] = a[p] + 1;
                        queue[tail++] = z;
                    }
                }
        }
        a = legs + s * 2 * n;
        fill_n(a, 2 * n, 16000);
        head = tail = 0;
        for (int k = 0; k < 8; k++)
            if (mask[src] & (1 << k)) {
                int z = src + offset[k];
                a[n + z] = 1;
                queue[tail++] = n + z;
            }
        while (head < tail) {
            int id = queue[head++], par = id / n, p = id % n;
            if (is_site[p])
                continue;
            for (int k = 0; k < 8; k++)
                if (mask[p] & (1 << k)) {
                    int z = (1 - par) * n + p + offset[k];
                    if (a[z] >= 16000) {
                        a[z] = a[id] + 1;
                        queue[tail++] = z;
                    }
                }
        }
    }
}
#include <queue>
#include <vector>
#include <tuple>
extern "C" __declspec(dllexport) void route_targets(const int16_t *legs, int n, const int *sites,
                                                    int pos, int fuel, int health, int phase,
                                                    int16_t *output) {
    using Node = tuple<int, int, int, int, int>;
    priority_queue<Node, vector<Node>, greater<Node>> queue;
    vector<pair<int, int>> visited[5][5][2];
    fill_n(output, 5, 16000);
    auto extend = [&](int at, int t, int f, int h, int first) {
        int clock = (t + phase) % 2;
        for (int s = 0; s < 5; s++)
            for (int parity = 0; parity < 2; parity++) {
                int d = legs[(s * 2 + parity) * n + at];
                if (d > min(f, 2 * h - clock))
                    continue;
                int nf = s < 2 ? 100 : f - d, nh = (s == 2 || s == 3) ? 100 : h - (clock + d) / 2,
                    who = first < 0 ? s : first;
                if (s == 4) {
                    output[who] = min((int)output[who], t + d);
                    continue;
                }
                if (nf > 0 && nh > 0 && t + d < output[who])
                    queue.emplace(t + d, s, nf, nh, who);
            }
    };
    extend(pos, 0, fuel, health, -1);
    while (!queue.empty()) {
        auto [t, s, f, h, who] = queue.top();
        queue.pop();
        if (t >= output[who])
            continue;
        auto &frontier = visited[who][s][(t + phase) % 2];
        bool dominated = false;
        for (auto q : frontier)
            if (q.first >= f && q.second >= h) {
                dominated = true;
                break;
            }
        if (dominated)
            continue;
        frontier.emplace_back(f, h);
        extend(sites[s], t, f, h, who);
    }
}
