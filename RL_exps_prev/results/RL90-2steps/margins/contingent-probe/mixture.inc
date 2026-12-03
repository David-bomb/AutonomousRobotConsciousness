// Form one posterior on maps before maximizing any continuation.
thread_local array<double, 2 * 8 * 7> strict_buffer{};
thread_local array<double, 8 * CONT> mixture_buffer{};
struct WeightedEvent { const ProbeEvent *event; double weight; };
void mixed_action(int first, const vector<WeightedEvent> &events) {
    const int reverse[] = {2, 3, 0, 1, 6, 7, 4, 5};
    Group fixed{};
    Groups by_distance, by_window, by_delta;
    double oracle = 0.;
    for (const auto &part : events) {
        const auto &e = *part.event;
        add_actions(by_distance, e.distances, e, part.weight);
        add_actions(by_window, (e.distances << 9) | e.window, e, part.weight);
        add_actions(by_delta, e.bin, e, part.weight);
        oracle += part.weight * *max_element(e.second.begin(), e.second.end());
        for (int k = 0; k < 8; ++k)
            fixed[k] += part.weight * e.second[k];
    }
    auto *t = &mixture_buffer[first * CONT];
    t[0] = group_value(by_distance);
    t[1] = group_value(by_window);
    t[2] = oracle;
    t[3] = by_distance.size();
    t[4] = by_window.size();
    t[5] = group_value(by_delta);
    t[6] = by_delta.size();
    for (int mode = 0; mode < 2; ++mode) {
        const auto &groups = mode ? by_window : by_distance;
        unordered_map<uint64_t, array<int, 2>> decisions;
        double *z = &strict_buffer[(mode * 8 + first) * 7];
        for (const auto &entry : groups) {
            const auto &v = entry.second;
            const int best = max_element(v.begin(), v.end()) - v.begin();
            int forward = reverse[first] == 0 ? 1 : 0;
            for (int k = 0; k < 8; ++k)
                if (k != reverse[first] && v[k] > v[forward])
                    forward = k;
            decisions[entry.first] = {best, forward};
            z[3] += v[best];
#ifdef GROUP_AUDIT
            group_rows.push_back({first, mode, entry.first, v});
#endif
        }
        z[4] = z[3] - *max_element(fixed.begin(), fixed.end());
        for (const auto &part : events) {
            const auto &e = *part.event;
            auto choices = decisions.at(mode ? (e.distances << 9) | e.window : e.distances);
            double next = e.second[choices[0]], forward = e.second[choices[1]];
            bool reverse_better = forward + .015 < e.back;
            z[0] += part.weight * reverse_better;
            z[1] += part.weight * max(0., e.start - e.back) * reverse_better;
            z[2] += part.weight * max(0., e.start - next);
            z[5] += part.weight * (e.back < 0. && e.start >= 0.);
            z[6] += part.weight * forward;
        }
    }
}
