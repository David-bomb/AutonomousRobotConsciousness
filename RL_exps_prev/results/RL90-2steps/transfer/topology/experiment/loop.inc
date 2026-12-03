bool loop_shape(const Board &b) {
    int open = 0;
    for (int y = 1; y < b.h - 1; y++)
        for (int x = 1; x < b.w - 1; x++) {
            int p = y * b.w + x;
            if (!b.cells[p])
                continue;
            open++;
            if (x % 2 == 0 && y % 2 == 0 &&
                !((b.cells[p - 1] && b.cells[p + 1]) || (b.cells[p - b.w] && b.cells[p + b.w])))
                return false;
        }
    return open == 2 * ((b.w - 1) / 2) * ((b.h - 1) / 2) - 1 + b.w * b.h / 30;
}
bool preserves_loop(const Board &b, int p) {
    int x = p % b.w, y = p / b.w;
    if ((x % 2) == (y % 2))
        return true;
    int d = x % 2 ? 1 : b.w, other = x % 2 ? b.w : 1;
    for (int z : {p - d, p + d})
        if (b.cells[z] && !(b.cells[z - other] && b.cells[z + other]))
            return false;
    return true;
}
bool fix_loops(Board &b, const char *memory, int goal, int origin, mt19937 &rng) {
    int n = b.n, w = b.w, h = b.h;
    auto unknown = [&](int p) { return memory[p] == '?' && p != goal; };
    for (int y = 2; y < h - 1; y += 2)
        for (int x = 2; x < w - 1; x += 2) {
            int p = y * w + x;
            if (!b.cells[p] ||
                ((b.cells[p - 1] && b.cells[p + 1]) || (b.cells[p - w] && b.cells[p + w])))
                continue;
            int orientation = 0, cost = 3;
            for (int d : {1, w})
                if ((b.cells[p - d] || unknown(p - d)) && (b.cells[p + d] || unknown(p + d))) {
                    int miss = 2 - b.cells[p - d] - b.cells[p + d];
                    if (miss < cost || (miss == cost && rng() % 2)) {
                        orientation = d;
                        cost = miss;
                    }
                }
            if (!orientation) {
                if (unknown(p)) {
                    b.toggle(p);
                    continue;
                }
                return false;
            }
            for (int z : {p - orientation, p + orientation})
                if (!b.cells[z])
                    b.toggle(z);
        }
    int count = 0;
    for (int i = 0; i < n; i++)
        count += b.cells[i];
    int goalcount = 2 * ((w - 1) / 2) * ((h - 1) / 2) - 1 + n / 30;
    vector<int> pool;
    for (int y = 1; y < h - 1; y++)
        for (int x = 1; x < w - 1; x++) {
            int p = y * w + x;
            if (unknown(p) && (!((x % 2) && (y % 2))))
                pool.push_back(p);
        }
    shuffle(pool.begin(), pool.end(), rng);
    for (int p : pool) {
        if (count == goalcount)
            break;
        int x = p % w, y = p / w;
        if (count < goalcount && !b.cells[p]) {
            if (x % 2 == 0 && y % 2 == 0 &&
                !((b.cells[p - 1] && b.cells[p + 1]) || (b.cells[p - w] && b.cells[p + w])))
                continue;
            b.toggle(p);
            count++;
        } else if (count > goalcount && b.cells[p] && preserves_loop(b, p)) {
            b.toggle(p);
            Field ds;
            b.bfs(origin, ds);
            bool connected = true;
            for (int i = 0; i < n && connected; i++)
                if (b.cells[i] && ds[i] >= INF)
                    connected = false;
            if (connected)
                count--;
            else
                b.toggle(p);
        }
    }
    return loop_shape(b);
}
