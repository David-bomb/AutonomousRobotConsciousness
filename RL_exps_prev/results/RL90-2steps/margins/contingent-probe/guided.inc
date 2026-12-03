// Sensor-directed cycle proposals. The subsequent exact eight-neighbor evaluation
// accepts or rejects the complete modified graph, including room diagonals.
bool guided_proposal(State &st, const Problem &p, mt19937 &rng, int root_override = -1,
                     int site_override = -1, int distance_override = -1) {
    if ((!st.loss && root_override < 0) || p.doors.empty())
        return p.propose(st, rng);
    auto &b = st.board;
    const int root = root_override >= 0 ? root_override : (p.old >= 0 && rng() % 2) ? p.old : p.pos;
    const int *target = root == p.pos ? p.now : p.before;
    Field from, to0, to1, parent;
    b.bfs(root, from, &parent);
    int kind = rng() % 2, aim = 0, truth = 0, pred = 0;
    for (int tries = 0; tries < 2; tries++, kind = 1 - kind) {
        int a = p.sites[2 * kind], c = p.sites[2 * kind + 1];
        aim = from[a] < from[c] ? a : c;
        truth = target[kind];
        pred = from[aim];
        if (truth != pred)
            break;
    }
    int q1 = p.sites[2 * kind], q2 = p.sites[2 * kind + 1];
    if (site_override >= 0) {
        q1 = q2 = aim = site_override;
        truth = distance_override;
        pred = from[aim];
    }
    if (pred == truth || pred >= INF)
        return p.propose(st, rng);
    int opening = -1, victim = -1;
    if (pred < truth) {
        vector<int> path;
        for (int x = aim; x != root; x = parent[x])
            if (p.memory[x] == '?' && x != p.sites[4] && ((x % p.w) % 2 != (x / p.w) % 2) &&
                p.can_remove(st, x))
                path.push_back(x);
        if (path.empty())
            return p.propose(st, rng);
        victim = path[rng() % path.size()];
        b.toggle(victim);
        b.bfs(root, from);
    }
    b.bfs(q1, to0);
    if (q2 == q1)
        to1 = to0;
    else
        b.bfs(q2, to1);
    double best = 1.e30;
    for (int gate : p.doors)
        if (!b.cells[gate] && gate != victim) {
            int d = (gate % p.w) % 2 ? p.w : 1, lo = gate - d, hi = gate + d;
            if (victim >= 0 && from[aim] >= INF && ((from[lo] >= INF) == (from[hi] >= INF)))
                continue;
            int newlength = min({(int)from[q1], (int)from[q2], from[lo] + 2 + min(to0[hi], to1[hi]),
                                 from[hi] + 2 + min(to0[lo], to1[lo])});
            if (pred > truth && newlength >= pred)
                continue;
            double noise = generate_canonical<double, 24>(rng);
            double key = abs(truth - newlength) + 1.7 * log(-log(max(1.e-10, noise)));
            if (key < best) {
                best = key;
                opening = gate;
            }
        }
    if (opening < 0) {
        if (victim >= 0)
            b.toggle(victim);
        return p.propose(st, rng);
    }
    if (victim < 0) {
        int d = (opening % p.w) % 2 ? p.w : 1, a = opening - d, c = opening + d;
        b.bfs(a, from, &parent, c);
        vector<int> choices;
        if (from[c] >= INF)
            return false;
        for (int x = c; x != a; x = parent[x])
            if (p.memory[x] == '?' && x != p.sites[4] && ((x % p.w) % 2 != (x / p.w) % 2) &&
                p.can_remove(st, x))
                choices.push_back(x);
        if (choices.empty())
            return false;
        victim = choices[rng() % choices.size()];
        b.toggle(victim);
    }
    b.toggle(opening);
    return true;
}
