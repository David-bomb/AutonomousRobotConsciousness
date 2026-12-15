// Privileged T01 teacher. No inference code links to this library.
#include <algorithm>
#include <array>
#include <functional>
#include <limits>
#include <memory>
#include <queue>
#include <string>
#include <utility>
#include <vector>

namespace {
constexpr int inf = std::numeric_limits<int>::max() / 4;
constexpr int dx[8] = {0, 1, 0, -1, 1, 1, -1, -1};
constexpr int dy[8] = {-1, 0, 1, 0, -1, 1, 1, -1};

struct State {
    int pos, fuel, health, parity;
};
struct Label {
    int steps, fuel, health;
};
struct Open {
    State state;
    int steps, bound;
    bool operator<(const Open& other) const {
        if (bound != other.bound) return bound > other.bound;
        return steps < other.steps;
    }
};

class Graph {
public:
    Graph(const char* cells, int width, int height, int goal)
        : width_(width), height_(height), goal_(goal), grid_(cells, width * height),
          next_(grid_.size()) {
        std::vector<int> fuels, repairs;
        for (int p = 0; p < static_cast<int>(grid_.size()); ++p) {
            const int x = p % width_, y = p / width_;
            next_[p].fill(-1);
            if (grid_[p] == '#') continue;
            if (grid_[p] == 'F') fuels.push_back(p);
            if (grid_[p] == 'R') repairs.push_back(p);
            for (int a = 0; a < 8; ++a) {
                const int nx = x + dx[a], ny = y + dy[a];
                if (!road(nx, ny) || !road(x, ny) || !road(nx, y)) continue;
                next_[p][a] = ny * width_ + nx;
            }
        }
        goal_distance_ = distance({goal_}, false);
        fuel_distance_ = distance(fuels, false);
        repair_distance_ = distance(repairs, false);
        via_fuel_ = distance(fuels, true);
        via_repair_ = distance(repairs, true);
    }

    void options(State s, int remaining, int* output) const {
        int blocked_answer = -2;
        for (int a = 0; a < 8; ++a) {
            const int dest = next_[s.pos][a];
            if (dest < 0 && blocked_answer != -2) {
                output[a] = blocked_answer;
                continue;
            }
            const State t = advance(s, dest);
            int answer = -1;
            if (remaining > 0) {
                if (t.pos == goal_) answer = 1;
                else if (t.fuel > 0 && t.health > 0) {
                    const int later = shortest(t, remaining - 1);
                    if (later >= 0) answer = later + 1;
                }
            }
            output[a] = answer;
            if (dest < 0) blocked_answer = answer;
        }
    }

private:
    int width_, height_, goal_;
    std::string grid_;
    std::vector<std::array<int, 8>> next_;
    std::vector<int> goal_distance_, fuel_distance_, repair_distance_, via_fuel_, via_repair_;

    bool road(int x, int y) const {
        return x >= 0 && y >= 0 && x < width_ && y < height_ && grid_[y * width_ + x] != '#';
    }

    std::vector<int> distance(const std::vector<int>& sources, bool via_goal) const {
        using Pair = std::pair<int, int>;
        std::priority_queue<Pair, std::vector<Pair>, std::greater<Pair>> queue;
        std::vector<int> result(grid_.size(), inf);
        for (int p : sources) {
            const int value = via_goal ? goal_distance_[p] : 0;
            if (value >= inf) continue;
            result[p] = value;
            queue.emplace(value, p);
        }
        while (!queue.empty()) {
            const auto [v, p] = queue.top();
            queue.pop();
            if (result[p] != v) continue;
            for (int n : next_[p]) {
                if (n < 0 || result[n] <= v + 1) continue;
                result[n] = v + 1;
                queue.emplace(v + 1, n);
            }
        }
        return result;
    }

    State advance(State s, int dest) const {
        --s.fuel;
        s.health -= s.parity;
        s.parity ^= 1;
        if (dest >= 0) {
            s.pos = dest;
            if (grid_[dest] == 'F') s.fuel = 100;
            if (grid_[dest] == 'R') s.health = 100;
        }
        return s;
    }

    int bound(State s) const {
        const int direct = goal_distance_[s.pos];
        const int wear = 2 * s.health - s.parity;
        int lower = direct;
        if (direct > s.fuel) {
            if (fuel_distance_[s.pos] > s.fuel) return inf;
            lower = std::max(lower, via_fuel_[s.pos]);
        }
        if (direct > wear) {
            if (repair_distance_[s.pos] > wear) return inf;
            lower = std::max(lower, via_repair_[s.pos]);
        }
        return lower;
    }

    bool direct_possible(State s) const {
        return goal_distance_[s.pos] <= std::min(s.fuel, 2 * s.health - s.parity);
    }

    int shortest(State start, int remaining) const {
        const int initial = bound(start);
        if (initial > remaining || initial >= inf) return -1;
        if (direct_possible(start)) return goal_distance_[start.pos];
        std::vector<std::vector<Label>> labels(grid_.size() * 2);
        std::priority_queue<Open> queue;
        auto insert = [&](State s, int steps, int lower) {
            if (lower > remaining - steps || lower >= inf) return;
            auto& at = labels[2 * s.pos + s.parity];
            for (const Label& l : at) {
                if (l.steps <= steps && l.fuel >= s.fuel && l.health >= s.health) return;
            }
            at.erase(std::remove_if(at.begin(), at.end(), [&](const Label& l) {
                return steps <= l.steps && s.fuel >= l.fuel && s.health >= l.health;
            }), at.end());
            at.push_back({steps, s.fuel, s.health});
            queue.push({s, steps, steps + lower});
        };
        insert(start, 0, initial);
        while (!queue.empty()) {
            const auto cur = queue.top();
            queue.pop();
            const State s = cur.state;
            const auto& at = labels[2 * s.pos + s.parity];
            if (std::none_of(at.begin(), at.end(), [&](const Label& l) {
                return l.steps == cur.steps && l.health == s.health && l.fuel == s.fuel;
            })) continue;
            if (s.pos == goal_) return cur.steps;
            if (direct_possible(s)) return cur.steps + goal_distance_[s.pos];
            bool waited = false;
            for (int dest : next_[s.pos]) {
                if (dest < 0 && waited) continue;
                if (dest < 0) waited = true;
                const State t = advance(s, dest);
                if (t.pos != goal_ && (t.fuel <= 0 || t.health <= 0)) continue;
                insert(t, cur.steps + 1, t.pos == goal_ ? 0 : bound(t));
            }
        }
        return -1;
    }
};
}

extern "C" __declspec(dllexport) void* e52_new(const char* grid, int w, int h, int goal) {
    try { return new Graph(grid, w, h, goal); }
    catch (...) { return nullptr; }
}
extern "C" __declspec(dllexport) void e52_drop(void* handle) {
    delete static_cast<Graph*>(handle);
}
extern "C" __declspec(dllexport) int e52_options(const void* handle, int pos, int fuel,
        int health, int elapsed, int remaining, int* output) {
    try {
        static_cast<const Graph*>(handle)->options({pos, fuel, health, elapsed & 1}, remaining, output);
        return 0;
    } catch (...) { return -1; }
}
