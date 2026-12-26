struct StockFit {
    double cost;
    int root, site, desired;
};
StockFit stock_fit(const State &s, const Problem &p) {
    int start = p.origin.p, steps = p.origin.steps, t = s.tier, fs = p.stock[0] + steps,
        hs = p.stock[1] + steps / 2, first = fs <= hs ? 0 : 2;
    const int lo1[] = {5, 3, 2, 0}, hi1[] = {8, 6, 4, 2}, lo2[] = {7, 5, 3, 1},
              hi2[] = {12, 9, 6, 4}, minimum[] = {28, 38, 48, 58};
    Field startdist, sd;
    s.board.bfs(start, startdist);
    int small = min(fs, hs), large = max(fs, hs), direct = startdist[p.sites[4]];
    StockFit ans{1.e6, start, p.sites[first], 0};
    auto clampval = [](int v, int lo, int hi) { return max(lo, min(hi, v)); };
    for (int i = first; i < first + 2; i++) {
        int fi = p.sites[i], d = startdist[fi],
            target1 = clampval(d, max(4, small - hi1[t]), min(27, small - lo1[t]));
        s.board.bfs(fi, sd);
        for (int j = 2 - first; j < 4 - first; j++) {
            int sec = p.sites[j], leg = sd[sec],
                target2 = clampval(leg, max(4, large - d - hi2[t]), min(43, large - d - lo2[t]));
            int e1 = abs(target1 - d), e2 = abs(target2 - leg);
            double cost =
                e1 + .70 * e2 + .22 * abs(direct - clampval(direct, minimum[t], minimum[t] + 26)) +
                .25 * max(0, direct + 2 - d - sd[p.sites[4]]) + .3 * max(0, large + 1 - direct);
            if (cost < ans.cost) {
                if (e1 >= .7 * e2 && e1 > 0)
                    ans = {cost, start, fi, target1};
                else if (e2 > 0)
                    ans = {cost, fi, sec, target2};
                else
                    ans = {cost, start, p.sites[4], clampval(direct, minimum[t], minimum[t] + 26)};
            }
        }
    }
    return ans;
}
