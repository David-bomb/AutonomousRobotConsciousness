#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <vector>
using namespace std;
namespace {
constexpr int MAX = 1600, INF = 16000, COLS = 6;
#ifdef SITE_OUT
constexpr int SITE_N = 8 * 5 + 3 * 4;
thread_local array<double, 3 * SITE_N> site_buffer{};
#endif
using Roads = array<uint8_t, MAX>;
using Field = array<int16_t, MAX>;
#ifdef EXPORT_EXAMPLES
thread_local bool capturing = false;
struct Example {
    int ancestor, family, tier, n;
    Roads cells;
};
thread_local vector<Example> examples;
#endif
struct Donor {
    int family, tier;
    vector<uint8_t> cells;
    double multiplicity = 1.;
};
unordered_map<int, vector<Donor>> library;
struct Board {
    int w, h, n, offset[8];
    Roads cells{}, adj{};
    Board(int width, int height) : w(width), h(height), n(w * h) {
        int offsets[] = {-w, 1, w, -1, 1 - w, 1 + w, w - 1, -1 - w};
        copy(offsets, offsets + 8, offset);
    }
    void update(int p) {
        int m = 0;
        if (cells[p]) {
            for (int i = 0; i < 4; ++i)
                if (cells[p + offset[i]])
                    m |= 1 << i;
            const int sides[] = {3, 6, 12, 9};
            for (int i = 0; i < 4; ++i)
                if ((m & sides[i]) == sides[i] && cells[p + offset[i + 4]])
                    m |= 1 << (i + 4);
        }
        adj[p] = (uint8_t)m;
    }
    void init() {
        for (int y = 1; y < h - 1; y++)
            for (int x = 1; x < w - 1; x++)
                update(y * w + x);
    }
    void toggle(int p) {
        cells[p] ^= 1;
        int y = p / w, x = p % w;
        for (int j = max(1, y - 1); j <= min(h - 2, y + 1); j++)
            for (int i = max(1, x - 1); i <= min(w - 2, x + 1); i++)
                update(j * w + i);
    }
    void bfs(int start, Field &ds, Field *prev = nullptr, int stop = -1) const {
        fill_n(ds.begin(), n, INF);
        int queue[MAX], head = 0, tail = 0;
        queue[tail++] = start;
        ds[start] = 0;
        while (head < tail) {
            int p = queue[head++];
            if (p == stop)
                return;
            int mask = adj[p];
            for (int k = 0; k < 8; k++)
                if (mask & (1 << k)) {
                    int q = p + offset[k];
                    if (ds[q] == INF) {
                        ds[q] = ds[p] + 1;
                        queue[tail++] = q;
                        if (prev)
                            (*prev)[q] = p;
                    }
                }
        }
    }
};
struct UF {
    array<int, MAX> parent;
    UF(int n) {
        for (int i = 0; i < n; i++)
            parent[i] = i;
    }
    int root(int p) {
        while (parent[p] != p) {
            p = parent[p] = parent[parent[p]];
        }
        return p;
    }
    bool join(int a, int b) {
        a = root(a);
        b = root(b);
        if (a == b)
            return false;
        parent[b] = a;
        return true;
    }
};
#ifdef LOOPFIX
#include "loop.inc"
#endif
#ifdef FAMILY
#include "family.inc"
#endif
struct State {
    Board board;
    int family, tier, ancestor = 0, loss = 0;
    double energy = 0.;
    State(int w, int h) : board(w, h) {}
};
struct Origin {
    int p = 0, steps = 0;
    double confidence = 1.;
};
struct Problem {
    int w, h, n, pos, old, now[2], before[2], stock[2], sites[5];
    const char *memory;
    vector<int> doors;
    Origin origin;
#ifdef FAMILY
    FamilyEvidence family;
#endif
    Problem(const char *m, int W, int H, int P, int O, const int *s, const int *r,
            const int *resources)
        : w(W), h(H), n(w * h), pos(P), old(O), memory(m) {
        copy(s, s + 5, sites);
        copy(r, r + 2, now);
        copy(r + 2, r + 4, before);
        copy(resources, resources + 2, stock);
        for (int y = 1; y < h - 1; y++)
            for (int x = 1; x < w - 1; x++) {
                int p = x + y * w;
                if ((x % 2) != (y % 2) && m[p] == '?' && p != sites[4])
                    doors.push_back(p);
            }

#ifdef FAMILY
        family.init(m, w, h, sites[4]);
#endif
        origin = {P, 0, 1.};
        if (O < 0)
            return;
        Board seen(w, h);
        for (int i = 0; i < n; i++)
            seen.cells[i] = m[i] != '?' && m[i] != '#';
        seen.init();
        Field ds, parent;
        seen.bfs(pos, ds, &parent);
        int shown = 0, best = 0;
        for (int i = 0; i < n; i++)
            shown += m[i] != '?' && m[i] != 'F' && m[i] != 'R';
        for (int c = 0; c < n; c++) {
            if (ds[c] >= INF || ds[c] > 48)
                continue;
            int x = c % w, y = c / w;
            bool full = true;
            for (int j = -1; j <= 1; j++)
                for (int i = -1; i <= 1; i++)
                    full &= m[(y + j) * w + x + i] != '?';
            if (!full)
                continue;
            Roads cover{};
            for (int p = c;; p = parent[p]) {
                int xx = p % w, yy = p / w;
                for (int j = -1; j <= 1; j++)
                    for (int i = -1; i <= 1; i++)
                        cover[(yy + j) * w + xx + i] = 1;
                if (p == pos)
                    break;
            }
            int hits = 0;
            for (int i = 0; i < n; i++)
                hits += cover[i] && m[i] != '?' && m[i] != 'F' && m[i] != 'R';
            if (hits > best) {
                best = hits;
                origin = {c, ds[c], exp(-.20 * (shown - hits))};
            }
        }
    }
    void materialize(State &st, const Donor &d, mt19937 &rng) const {
        auto &b = st.board;
        st.family = d.family;
        st.tier = d.tier;
        copy(d.cells.begin(), d.cells.end(), b.cells.begin());
        for (int i = 0; i < n; i++)
            if (memory[i] != '?')
                b.cells[i] = memory[i] != '#';
        b.cells[sites[4]] = 1;

#ifdef CONNECTED
        for (int y = 2; y < h - 1; y += 2)
            for (int x = 2; x < w - 1; x += 2) {
                int i = y * w + x;
                if (!b.cells[i])
                    continue;
                bool isolated = true;
                vector<int> choices;
                for (int d : {1, -1, w, -w}) {
                    isolated &= !b.cells[i + d];
                    if (memory[i + d] == '?' && (i + d) % w > 0 && (i + d) % w < w - 1 &&
                        (i + d) / w > 0 && (i + d) / w < h - 1)
                        choices.push_back(i + d);
                }
                if (isolated && !choices.empty())
                    b.cells[choices[rng() % choices.size()]] = 1;
            }
#endif

#ifdef FAMILY
        if (st.family < 2) {
            UF forest(n);
            vector<int> candidates, extra;
            for (int y = 1; y < h - 1; y++)
                for (int x = 1; x < w - 1; x++)
                    if ((x % 2) != (y % 2)) {
                        int z = y * w + x, d = x % 2 ? w : 1;
                        if (memory[z] != '?' || z == sites[4]) {
                            if (b.cells[z])
                                forest.join(z - d, z + d);
                            continue;
                        }
                        if (b.cells[z])
                            candidates.push_back(z);
                        else
                            extra.push_back(z);
                        b.cells[z] = 0;
                    }
            shuffle(candidates.begin(), candidates.end(), rng);
            shuffle(extra.begin(), extra.end(), rng);
            candidates.insert(candidates.end(), extra.begin(), extra.end());
            for (int z : candidates) {
                int d = (z % w) % 2 ? w : 1;
                if (forest.join(z - d, z + d))
                    b.cells[z] = 1;
            }
        } else if (st.family == 3) {
            for (int i = 0; i < n; i++) {
                if (family.core[i])
                    b.cells[i] = 1;
                if (family.forbid[i])
                    b.cells[i] = 0;
            }
        }
#endif
        UF link(n);
        for (int y = 1; y < h - 1; y++)
            for (int x = 1; x < w - 1; x++) {
                int p = y * w + x;
                if (b.cells[p]) {
                    if (b.cells[p + 1])
                        link.join(p, p + 1);
                    if (b.cells[p + w])
                        link.join(p, p + w);
                }
            }
        auto edits = doors;
        shuffle(edits.begin(), edits.end(), rng);
        for (int p : edits)
            if (!b.cells[p]) {
                int d = (p % w) % 2 ? w : 1;
                if (link.join(p - d, p + d)) {
                    b.cells[p] = 1;
                    link.join(p, p - d);
                }
            }
        b.init();
#ifdef LOOPFIX
        if (st.family == 2 && !fix_loops(b, memory, sites[4], pos, rng)) {
            st.loss = 999;
            return;
        }
#endif
        st.loss = residual(b);
    }
    int residual(const Board &b) const {
        Field ds;
        int err = 0;
        for (int j = 0; j < (old >= 0 ? 2 : 1); j++) {
            b.bfs(j ? old : pos, ds);
#ifdef CONNECTED
            if (j == 0) {
                for (int i = 0; i < n; i++)
                    if (b.cells[i] && ds[i] >= INF)
                        return 999;
            }
#endif
            for (int k = 0; k < 2; k++) {
                int val = min(ds[sites[2 * k]], ds[sites[2 * k + 1]]);
                err += min(70, abs(val - (j ? before[k] : now[k])));
            }
        }
        return err;
    }
    bool can_remove(const State &st, int p) const {
#ifdef LOOPFIX
        if (st.family == 2 && !preserves_loop(st.board, p))
            return false;
#endif
#ifdef FAMILY
        if (st.family == 3) {
            if (family.core[p])
                return false;
            const auto &b = st.board;
            int d = (p % w) % 2 ? 1 : w;
            if (b.cells[p - d] || b.cells[p + d])
                return false;
        }
#endif
        return true;
    }
    bool propose(State &st, mt19937 &rng) const {
        if (doors.empty())
            return false;
        auto &b = st.board;
        int newdoor = -1;
        for (int i = 0; i < 16; i++) {
            int p = doors[rng() % doors.size()];
            if (!b.cells[p]) {
                newdoor = p;
                break;
            }
        }
        if (newdoor < 0)
            return false;
        int dir = (newdoor % w) % 2 ? w : 1, a = newdoor - dir, c = newdoor + dir;
        Field ds, prev;
        b.bfs(a, ds, &prev, c);
        if (ds[c] >= INF)
            return false;
        vector<int> removable;
        for (int p = c; p != a; p = prev[p])
            if (memory[p] == '?' && p != sites[4] && ((p % w) % 2 != (p / w) % 2) &&
                can_remove(st, p))
                removable.push_back(p);
        if (removable.empty())
            return false;
        int victim = removable[rng() % removable.size()];
        b.toggle(newdoor);
        b.toggle(victim);
        return true;
    }
};
#ifdef GUIDED
#ifdef JOINT
#include "stock.inc"
#endif
#include "guided.inc"
#endif
#ifdef PROBE
#include "probe.inc"
#ifdef PRECISE
#include "mixture.inc"
#endif
#endif
struct Sample {
#ifdef PROBE
    array<ProbeEvent, 8> probes;
#endif
    int loss, family, tier, ancestor;
    double cert;
    array<double, 8 * COLS> feature{};
#ifdef SITE_OUT
    array<double, SITE_N> specific{};
#endif
};
inline double outside(int x, int low, int high) { return max(0, low - x) + max(0, x - high); }
Sample measure(const State &st, const Problem &p) {
    const Board &b = st.board;
    const int *S = p.sites;
    Field ds[5];
    for (int i = 0; i < 5; i++)
        b.bfs(S[i], ds[i]);
    Sample sample;
    sample.loss = st.loss;
    sample.ancestor = st.ancestor;
    sample.family = st.family;
    sample.tier = st.tier;
    int f = p.stock[0], h = p.stock[1], start = p.origin.p, t = p.origin.steps;
    const int lo1[] = {5, 3, 2, 0}, hi1[] = {8, 6, 4, 2}, lo2[] = {7, 5, 3, 1},
              hi2[] = {12, 9, 6, 4}, direct[] = {28, 38, 48, 58};
    int fs = f + t, hs = h + t / 2, first = fs <= hs ? 0 : 2;
    double best = 100.;
    array<double, 4> certificate = {50., 50., 50., 50.};
    for (int i = first; i < first + 2; i++)
        for (int j = 2 - first; j < 4 - first; j++) {
            int d = ds[i][start], leg = ds[j][S[i]], distB = ds[4][start], tier = st.tier;
            double err = outside(min(fs, hs) - d, lo1[tier], hi1[tier]) +
                         outside(max(fs, hs) - d - leg, lo2[tier], hi2[tier]) * .65;
            err += outside(distB, direct[tier], direct[tier] + 26) * .30 +
                   max(0, distB + 2 - d - ds[4][S[i]]) * .30 + max(0, leg + ds[4][S[j]] - 99) * .25;
            best = min(best, err);
            certificate[i] = min(certificate[i], err);
        }
    sample.cert = min(35., best) * p.origin.confidence;
    double plan[5], prior[4];
    fill(plan, plan + 5, -1000.);
    plan[4] = -.045 * ds[4][p.pos] - 1.8 * max(0, ds[4][p.pos] - min(f, 2 * h - 1));
    for (int i = 0; i < 4; i++) {
        int d = ds[i][p.pos], goal = ds[4][S[i]], last = min(100, i < 2 ? 2 * h - 1 - d : f - d);
        int deficit = max(0, d - min(f, 2 * h - 1)) + max(0, goal - last);
        plan[i] = -.045 * (d + goal) - 1.8 * deficit;
        for (int j = 0; j < 4; j++)
            if ((i < 2) != (j < 2)) {
                int leg = ds[j][S[i]], end = ds[4][S[j]],
                    resources = i < 2 ? min(100, 2 * h - 1 - d) : min(199, f - d);
                int residual = i < 2 ? min(199, 100 - leg) : min(100, 199 - leg);
                deficit = max(0, d - min(f, 2 * h - 1)) + max(0, leg - resources) +
                          max(0, end - residual);
                plan[i] = max(plan[i], -.045 * (d + leg + end) - 1.8 * deficit);
            }
        prior[i] = exp(-min(35., certificate[i] - best) * .6);
    }

#ifdef PROBE
    probe_events(b, p, ds, sample.probes);
#endif
    double maxplan = *max_element(plan, plan + 5), sumplan = 0., sumcert = 0.;
    for (double &z : plan) {
        z = exp(max(-45., (z - maxplan) * 1.1));
        sumplan += z;
    }
    for (double z : prior)
        sumcert += z;

#ifdef SITE_OUT
    for (int i = 0; i < 4; i++) {
        int other = i ^ 1;
        sample.specific[40 + i] = ds[i][p.pos] < ds[other][p.pos]    ? 1.
                                  : ds[i][p.pos] == ds[other][p.pos] ? .5
                                                                     : 0.;
        sample.specific[44 + i] = prior[i] / sumcert;
        sample.specific[48 + i] = plan[i] / sumplan;
    }
#endif
    for (int k = 0; k < 8; k++)
        if (b.adj[p.pos] & (1 << k)) {
            int next = p.pos + b.offset[k];
#ifdef SITE_OUT
            for (int i = 0; i < 5; i++)
                sample.specific[5 * k + i] = ds[i][next] < ds[i][p.pos];
#endif
            double *row = sample.feature.data() + k * COLS;
            for (int i = 0; i < 5; i++)
                if (ds[i][next] < ds[i][p.pos]) {
                    row[2] += plan[i] / sumplan;
                    if (i < 4)
                        row[3] += prior[i] / sumcert;
                    else
                        row[4] = 1.;
                }
            for (int i = 0; i < 2; i++)
                row[i] = min(ds[2 * i][next], ds[2 * i + 1][next]) <
                         min(ds[2 * i][p.pos], ds[2 * i + 1][p.pos]);
            row[5] = .5 * (row[2] + row[3]);
        }
    return sample;
}
} // namespace
extern "C" __declspec(dllexport) int load_prior(const char *file) {
    if (!library.empty())
        return 1;
    ifstream f(file, ios::binary);
    char magic[4];
    int size;
    f.read(magic, 4);
    f.read((char *)&size, 4);
    if (!f || memcmp(magic, "TOP3", 4) || (size != 8000 && size != 6400))
        return 0;
    for (int i = 0; i < size; i++) {
        uint8_t header[4];
        f.read((char *)header, 4);
        int w = header[0], h = header[1];
        if (w * h > MAX)
            return 0;
        vector<uint8_t> grid(w * h);
        f.read((char *)grid.data(), w * h);

#ifdef FAMILY
        fit_patterns(grid, w, h, header[2]);
#endif
        for (int t = 0; t < 8; t++) {
            int W = t & 4 ? h : w, H = t & 4 ? w : h;
#ifdef FAMILY
            if (header[2] == 3 && ((t & 4) || ((t & 1) && W % 4 != 3) || ((t & 2) && H % 4 != 3)))
                continue;
#endif
            Donor d{header[2], header[3], vector<uint8_t>(w * h)};
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++) {
                    int X = t & 4 ? y : x, Y = t & 4 ? x : y;
                    if (t & 1)
                        X = W - 1 - X;
                    if (t & 2)
                        Y = H - 1 - Y;
                    d.cells[Y * W + X] = grid[y * w + x];
                }

#ifdef FAMILY
            if (d.family == 3)
                d.multiplicity = 8. / ((W % 4 == 3 ? 2 : 1) * (H % 4 == 3 ? 2 : 1));
#endif
            library[W * 64 + H].push_back(move(d));
        }
    }
    return f.good() ? 1 : 0;
}
extern "C" __declspec(dllexport) int infer(const char *memory, int w, int h, int pos, int prev,
                                           const int *sites, const int *readings, const int *stocks,
                                           int effort, double *out, double *info) {

#ifdef EXPORT_EXAMPLES
    if (capturing)
        examples.clear();
#endif

#ifdef SITE_OUT
    site_buffer.fill(0.);
#endif
    fill_n(out, 3 * 8 * COLS, 0.);
    fill_n(info, 16, 0.);
    if (w * h > MAX)
        return 0;
    auto found = library.find(w * 64 + h);
    if (found == library.end())
        return 0;
    Problem p(memory, w, h, pos, prev, sites, readings, stocks);
    auto &lib = found->second;
    vector<int> fixed;
    uint32_t seed = 2166136261u;
    for (int i = 0; i < w * h; i++) {
        seed = (seed ^ (uint8_t)memory[i]) * 16777619u;
        if (memory[i] != '?')
            fixed.push_back(i);
    }
    mt19937 gen(seed ^ pos);
    uniform_real_distribution<double> uniform(0., 1.);
    vector<pair<double, int>> ranks;
    for (int j = 0; j < (int)lib.size(); j++) {
        const auto &d = lib[j];
        int errors = !d.cells[sites[4]];
        for (int i : fixed)
            if (d.cells[i] != (memory[i] != '#'))
                errors += (memory[i] == 'F' || memory[i] == 'R') ? 2 : 1;
        double jitter = -log(-log(max(1.e-9, uniform(gen))));
        double score = errors - 1.3 * jitter;
#ifdef FAMILY
        if (!p.family.allowed[d.family])
            continue;
        score -= 1.3 * (p.family.loglike[d.family] + log(d.multiplicity));
#endif
        ranks.emplace_back(score, j);
    }
    if (ranks.size() < 4)
        return 0;
    int seeds = min((int)ranks.size(), max(10, effort / 2));
    partial_sort(ranks.begin(), ranks.begin() + seeds, ranks.end());
    vector<State> initial;
    vector<Sample> samples;
    unordered_set<uint64_t> has;
    auto save = [&](const State &s) {
#ifdef CONNECTED
        if (s.loss >= 999)
            return;
#endif
        uint64_t hsh = 1469598103934665603ull;
        for (int j = 0; j < p.n; j++)
            hsh = (hsh ^ s.board.cells[j]) * 1099511628211ull;
        if (has.insert(hsh).second) {
            samples.push_back(measure(s, p));
#ifdef EXPORT_EXAMPLES
            if (capturing && s.loss == 0 && examples.size() < 8) {
                bool fresh = true;
                for (auto &ex : examples)
                    fresh &= ex.ancestor != s.ancestor;
                if (fresh)
                    examples.push_back({s.ancestor, s.family, s.tier, p.n, s.board.cells});
            }
#endif
        }
    };
    for (int j = 0; j < seeds; j++) {
        State st(w, h);
        p.materialize(st, lib[ranks[j].second], gen);
        st.ancestor = j;
        st.energy = st.loss;
#ifdef JOINT
        st.energy += p.origin.confidence * .75 * min(90., stock_fit(st, p).cost);
#endif
        initial.push_back(st);
        save(st);
    }
    stable_sort(initial.begin(), initial.end(),
                [](const State &a, const State &b) { return a.energy < b.energy; });
    const double temperature[] = {.55, 1.5, 4., 10.};
    vector<State> state(initial.begin(), initial.begin() + 4);
    for (int step = 0; step < effort; step++) {
        for (int k = 0; k < 4; k++) {
            State candidate = state[k];
#ifdef GUIDED
            bool changed;
#ifdef JOINT
            if (p.origin.confidence > .27 && gen() % 100 < (candidate.loss ? 32 : 70)) {
                auto fit = stock_fit(candidate, p);
                changed = guided_proposal(candidate, p, gen, fit.root, fit.site, fit.desired);
            } else
#endif
                changed = (candidate.loss && gen() % 5 != 0) ? guided_proposal(candidate, p, gen)
                                                             : p.propose(candidate, gen);
#else
            bool changed = p.propose(candidate, gen);
#endif
            if (changed) {
                candidate.loss = p.residual(candidate.board);
#ifdef LOOPFIX
                if (candidate.family == 2 && !loop_shape(candidate.board))
                    candidate.loss = 999;
#endif
                candidate.energy = candidate.loss;
#ifdef JOINT
                candidate.energy +=
                    p.origin.confidence * .75 * min(90., stock_fit(candidate, p).cost);
#endif
                double ds = candidate.energy - state[k].energy;
                if (ds <= 0 || uniform(gen) < exp(-ds / temperature[k]))
                    state[k] = candidate;
            }
            if (step % 4 == 3)
                save(state[k]);
        }
        if (step % 4 == 3) {
            int k = (step / 4) % 3;
            double score = (1. / temperature[k] - 1. / temperature[k + 1]) *
                           (state[k].energy - state[k + 1].energy);
            if (score >= 0 || uniform(gen) < exp(score))
                swap(state[k], state[k + 1]);
        }
    }
    if (samples.empty())
        return 0;
    int minloss = 1000;
    for (auto &s : samples)
        minloss = min(minloss, s.loss);
    array<double, 3> maxlog = {-1.e6, -1.e6, -1.e6}, tot{}, square{};

#ifdef PROBE
    probe_buffer.fill(0.);
    contingent_buffer.fill(0.);
#ifdef GROUP_AUDIT
    group_rows.clear();
#endif
    Groups weak[3][8], full[3][8], delta[3][8];
    double bins[3][8][9][3]{};
#endif
    vector<int> lineage(seeds), elite(seeds);
    for (auto &s : samples) {
        lineage[s.ancestor]++;
        if (s.loss == minloss)
            elite[s.ancestor]++;
    }
    for (int c : elite)
        info[12] += c > 0;
    for (int j = 0; j < seeds; j++)
        info[13] += initial[j].loss == 0;
    auto weights = [&](const Sample &s) {
#ifdef GUIDED
        double balanced = log((double)lineage[s.ancestor]);
        double n = log((double)max(1, elite[s.ancestor]));
        return array<double, 3>{-.85 * (s.loss - minloss) - balanced,
                                -1.7 * (s.loss - minloss) - .35 * s.cert - balanced,
                                (s.loss == minloss ? 0. : -80.) - .6 * s.cert - n};
#else
        return array<double, 3>{-.75 * (s.loss - minloss), -1.3 * (s.loss - minloss) - .35 * s.cert,
                                -2.3 * (s.loss - minloss) - .85 * s.cert};
#endif
    };
    for (auto &s : samples) {
        auto wgt = weights(s);
        for (int j = 0; j < 3; j++)
            maxlog[j] = max(maxlog[j], wgt[j]);
    }
    for (auto &s : samples) {
        auto wgt = weights(s);
        for (int j = 0; j < 3; j++) {
            double wt = exp(wgt[j] - maxlog[j]);
            tot[j] += wt;
            square[j] += wt * wt;
            for (int k = 0; k < 8 * COLS; k++)
                out[j * 8 * COLS + k] += wt * s.feature[k];
#ifdef SITE_OUT
            for (int k = 0; k < SITE_N; k++)
                site_buffer[j * SITE_N + k] += wt * s.specific[k];
#endif

#ifdef PROBE
            for (int a = 0; a < 8; a++) {
                auto &e = s.probes[a];
                if (e.bin < 0)
                    continue;
                auto *g = bins[j][a][e.bin];
                g[0] += wt;
                g[1] += wt * e.back;
                g[2] += wt * e.forward;
                add_actions(weak[j][a], e.distances, e, wt);
                add_actions(full[j][a], (e.distances << 9) | e.window, e, wt);
                add_actions(delta[j][a], e.bin, e, wt);
                double *c = &contingent_buffer[(8 * j + a) * CONT];
                c[2] += wt * *max_element(e.second.begin(), e.second.end());
                double *z = &probe_buffer[(j * 8 + a) * 7];
                double lost = max(0., e.start - e.back);
                z[0] += wt * (e.forward + .015 < e.back);
                z[1] += wt * lost * (e.forward + .015 < e.back);
                z[2] += wt * max(0., e.start - max(e.forward, e.back));
                z[5] += wt * (e.back < 0. && e.start >= 0.);
                z[6] += wt * e.forward;
            }
#endif
            if (j == 1)
                info[8 + s.family] += wt;
        }
        info[2] += (s.loss == 0);
    }
    for (int j = 0; j < 3; j++) {
        for (int k = 0; k < 8 * COLS; k++)
            out[j * 8 * COLS + k] /= tot[j];
#ifdef SITE_OUT
        for (int k = 0; k < SITE_N; k++)
            site_buffer[j * SITE_N + k] /= tot[j];
#endif
        info[3 + j] = tot[j] * tot[j] / square[j];
    }
    for (int k = 8; k < 12; k++)
        info[k] /= tot[1];

#ifdef PROBE
    for (int j = 0; j < 3; j++)
        for (int a = 0; a < 8; a++) {
            double *z = &probe_buffer[(8 * j + a) * 7];
            double sumBack = 0., sumForward = 0.;
            double *c = &contingent_buffer[(8 * j + a) * CONT];
            c[0] = group_value(weak[j][a]) / tot[j];
            c[1] = group_value(full[j][a]) / tot[j];
            c[2] /= tot[j];
            c[3] = weak[j][a].size();
            c[4] = full[j][a].size();
            c[5] = group_value(delta[j][a]) / tot[j];
            c[6] = delta[j][a].size();
#if defined(GROUP_AUDIT) && !defined(PRECISE)
            if (j == 0) {
                for (const auto &entry : weak[j][a])
                    group_rows.push_back({a, 0, entry.first, entry.second});
                for (const auto &entry : full[j][a])
                    group_rows.push_back({a, 1, entry.first, entry.second});
            }
#endif
            for (auto &event : bins[j][a]) {
                z[3] += max(event[1], event[2]);
                sumBack += event[1];
                sumForward += event[2];
            }
            z[4] = z[3] - max(sumBack, sumForward);
            for (int d = 0; d < 7; d++)
                z[d] /= tot[j];
        }
#endif
#ifdef PRECISE
    strict_buffer.fill(0.);
    mixture_buffer.fill(0.);
    array<vector<WeightedEvent>, 8> weighted;
    for (const auto &sample : samples) {
        const auto w = weights(sample);
        const double probability = .62 * exp(w[0] - maxlog[0]) / tot[0] + .38 * exp(w[1] - maxlog[1]) / tot[1];
        for (int a = 0; a < 8; ++a)
            if (sample.probes[a].bin >= 0)
                weighted[a].push_back({&sample.probes[a], probability});
    }
    for (int a = 0; a < 8; ++a)
        mixed_action(a, weighted[a]);
#endif
    info[0] = (double)samples.size();
    info[1] = minloss;
    info[6] = p.origin.steps;
    info[7] = p.origin.confidence;
    return 1;
}

#ifdef EXPORT_EXAMPLES
extern "C" __declspec(dllexport) void enable_examples(int enabled) {
    capturing = enabled != 0;
    examples.clear();
}
extern "C" __declspec(dllexport) int copy_example(int index, uint8_t *cells, int *labels) {
    if (index < 0 || index >= (int)examples.size())
        return 0;
    auto &ex = examples[index];
    copy_n(ex.cells.begin(), ex.n, cells);
    labels[0] = ex.ancestor;
    labels[1] = ex.family;
    labels[2] = ex.tier;
    return ex.n;
}
#endif

#ifdef SITE_OUT
extern "C" __declspec(dllexport) void site_readout(double *dst) {
    copy(site_buffer.begin(), site_buffer.end(), dst);
}
#endif

#ifdef PROBE
extern "C" __declspec(dllexport) void probe_readout(double *dst) {
    copy(probe_buffer.begin(), probe_buffer.end(), dst);
}
extern "C" __declspec(dllexport) void contingent_readout(double *dst) {
    copy(contingent_buffer.begin(), contingent_buffer.end(), dst);
}
#ifdef PRECISE
extern "C" __declspec(dllexport) void mixed_readout(double *grouped, double *strict) {
    copy(mixture_buffer.begin(), mixture_buffer.end(), grouped);
    copy(strict_buffer.begin(), strict_buffer.end(), strict);
}
#endif
#ifdef GROUP_AUDIT
extern "C" __declspec(dllexport) int group_readout(int index, int *meta, double *scores) {
    if (index < 0 || index >= static_cast<int>(group_rows.size()))
        return 0;
    const auto &row = group_rows[index];
    uint64_t d = row.mode ? row.key >> 9 : row.key;
    meta[0] = row.first;
    meta[1] = row.mode;
    meta[2] = d >> 16;
    meta[3] = d & 65535;
    meta[4] = row.mode ? row.key & 511 : -1;
    copy(row.actions.begin(), row.actions.end(), scores);
    return 1;
}
#endif
#endif
