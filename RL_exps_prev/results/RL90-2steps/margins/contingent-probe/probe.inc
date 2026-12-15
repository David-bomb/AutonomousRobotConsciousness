// Two-step probe under the observed fuel and wear budgets. Outward and return
// each cost one physical action. A decision to turn back may depend only on the
// predicted pair of next distance readings in the mixture of compatible worlds.
struct ProbeEvent {
    int bin = -1;
    uint64_t distances = 0, window = 0;
    array<double, 8> second{};
    double back = 0., forward = 0., start = 0.;
};
double itinerary(const Field *ds, const int *site, int pos, int fuel, int ticks) {
    if (pos == site[4])
        return 1.0;
    if (fuel <= 0 || ticks <= 0)
        return -1.;
    double best = -2.;
    auto route = [&](int length, int deficit) {
        double value = deficit == 0 ? 1. - .0015 * min(150, length)
                                    : -.12 - .06 * min(13, deficit) - .0005 * min(150, length);
        best = max(best, value);
    };
    int direct = ds[4][pos];
    route(direct, max(0, direct - min(fuel, ticks)));
    for (int i = 0; i < 4; i++) {
        int d = ds[i][pos], end = ds[4][site[i]], first = max(0, d - min(fuel, ticks));
        int f = i < 2 ? 100 : fuel - d, h = i < 2 ? ticks - d : 199;
        if (f <= 0 || h <= 0)
            first += 1;
        route(d + end, first + max(0, end - min(f, h)));
        for (int j = 0; j < 4; j++)
            if ((i < 2) != (j < 2)) {
                int leg = ds[j][site[i]], last = ds[4][site[j]], mid = max(0, leg - min(f, h));
                int f2 = j < 2 ? 100 : f - leg, h2 = j < 2 ? h - leg : 199;
                if (f2 <= 0 || h2 <= 0)
                    mid += 1;
                route(d + leg + last, first + mid + max(0, last - min(f2, h2)));
            }
    }
    return best;
}
void after_step(const int *sites, int pos, int &fuel, int &ticks) {
    fuel--;
    ticks--;
    for (int k = 0; k < 4; k++)
        if (pos == sites[k]) {
            if (k < 2)
                fuel = 100;
            else
                ticks = 199;
        }
}
void probe_events(const Board &b, const Problem &p, const Field *ds, array<ProbeEvent, 8> &events) {
    int f = p.stock[0], h = 2 * p.stock[1] - 1;
    double start = itinerary(ds, p.sites, p.pos, f, h);
    int current[2];
    for (int j = 0; j < 2; j++)
        current[j] = min(ds[2 * j][p.pos], ds[2 * j + 1][p.pos]);
    for (int a = 0; a < 8; a++)
        if (b.adj[p.pos] & (1 << a)) {
            int next = p.pos + b.offset[a], fn = f, hn = h;
            after_step(p.sites, next, fn, hn);
            auto &e = events[a];
            e.start = start;
            e.bin = 0;
            for (int j = 0; j < 2; j++) {
                int measured = min(ds[2 * j][next], ds[2 * j + 1][next]);
                e.distances = (e.distances << 16) | measured;
                int d = measured - current[j];
                e.bin = e.bin * 3 + 1 + max(-1, min(1, d));
            }
            // Station and goal labels at fixed coordinates are shared by every particle.
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx)
                    e.window = (e.window << 1) | b.cells[next + dy * b.w + dx];
            if (next == p.sites[4]) {
                e.back = e.forward = 1.;
                e.second.fill(1.);
                continue;
            }
            if (fn <= 0 || hn <= 0) {
                e.back = e.forward = -1.;
                e.second.fill(-1.);
                continue;
            }
            e.back = -1.;
            e.forward = -1.;
            // An obstructed concrete action consumes a turn and cannot refill at rest.
            e.second.fill(itinerary(ds, p.sites, next, fn - 1, hn - 1));
            for (int k = 0; k < 8; k++)
                if (b.adj[next] & (1 << k)) {
                    int end = next + b.offset[k], f2 = fn, h2 = hn;
                    after_step(p.sites, end, f2, h2);
                    double v = itinerary(ds, p.sites, end, f2, h2);
                    e.second[k] = v;
                    if (end == p.pos)
                        e.back = v;
                    else
                        e.forward = max(e.forward, v);
                }
        }
}
thread_local array<double, 3 * 8 * 7> probe_buffer{};
using Group = array<double, 8>;
using Groups = unordered_map<uint64_t, Group>;
#ifdef GROUP_AUDIT
struct GroupRow {
    int first, mode;
    uint64_t key;
    Group actions;
};
thread_local vector<GroupRow> group_rows;
#endif
constexpr int CONT = 7;
thread_local array<double, 3 * 8 * CONT> contingent_buffer{};
void add_actions(Groups &groups, uint64_t key, const ProbeEvent &event, double weight) {
    auto &values = groups[key];
    for (int k = 0; k < 8; ++k)
        values[k] += weight * event.second[k];
}
double group_value(const Groups &groups) {
    double value = 0.;
    for (const auto &entry : groups)
        value += *max_element(entry.second.begin(), entry.second.end());
    return value;
}
