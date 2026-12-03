// Marginals are fitted from the 6,400 or 8,000 donor grids, before rotations.
int patterns[4][16][256]{}, totals[4][16]{};
int pattern_bucket(int x, int y, int w, int h) {
    int edge = min({x, y, w - 1 - x, h - 1 - y});
    return (x % 2) + 2 * (y % 2) + 4 * min(3, edge - 1);
}
void fit_patterns(const vector<uint8_t> &g, int w, int h, int family) {
    int off[] = {-w, 1, w, -1, 1 - w, 1 + w, w - 1, -1 - w};
    for (int y = 1; y < h - 1; y++)
        for (int x = 1; x < w - 1; x++) {
            int p = y * w + x;
            if (!g[p])
                continue;
            int bits = 0;
            for (int i = 0; i < 8; i++)
                bits |= g[p + off[i]] << i;
            int b = pattern_bucket(x, y, w, h);
            patterns[family][b][bits]++;
            totals[family][b]++;
        }
}
struct FamilyEvidence {
    bool allowed[4] = {true, true, true, true};
    double loglike[4]{};
    Roads core{}, forbid{};
    void init(const char *m, int w, int h, int goal) {
        int n = w * h;
        auto open = [&](int p) { return p == goal || (m[p] != '?' && m[p] != '#'); };
        int off[] = {-w, 1, w, -1, 1 - w, 1 + w, w - 1, -1 - w};
        Roads used{};
        UF links(n);
        int cycles = 0;
        for (int y = 1; y < h - 1; y++)
            for (int x = 1; x < w - 1; x++) {
                int p = w * y + x;
                if (!open(p))
                    continue;
                if ((x % 2) != (y % 2)) {
                    int d = x % 2 ? w : 1;
                    if (!links.join(p - d, p + d))
                        cycles++;
                }
                if (x % 2 == 0 && y % 2 == 0) {
                    allowed[0] = allowed[1] = false;
                    int cx = x + (x % 4 == 2 ? 1 : -1), cy = y + (y % 4 == 2 ? 1 : -1);
                    if (cx < 3 || cy < 3 || cx >= w - 3 || cy >= h - 3)
                        allowed[3] = false;
                    else
                        for (int j = -1; j <= 1; j++)
                            for (int i = -1; i <= 1; i++) {
                                int c = (cy + j) * w + cx + i;
                                if (m[c] == '#')
                                    allowed[3] = false;
                                core[c] = 1;
                            }
                    if ((m[p - 1] == '#' || m[p + 1] == '#') &&
                        (m[p - w] == '#' || m[p + w] == '#'))
                        allowed[2] = false;
                }
                if (used[p])
                    continue;
                bool full = true;
                int bits = 0;
                for (int k = 0; k < 8; k++) {
                    int a = p + off[k];
                    full &= m[a] != '?';
                    bits |= open(a) << k;
                }
                if (!full)
                    continue;
                int b = pattern_bucket(x, y, w, h);
                for (int fam = 0; fam < 4; fam++) {
                    double prob = (patterns[fam][b][bits] + .5) / (totals[fam][b] + 128.);
                    loglike[fam] += .58 * log(prob);
                }
                for (int j = -1; j <= 1; j++)
                    for (int i = -1; i <= 1; i++)
                        used[p + j * w + i] = 1;
            }
        if (cycles)
            allowed[0] = allowed[1] = false;
        if (cycles > w * h / 30)
            allowed[2] = false;
        for (int y = 3; y < h - 3; y += 4)
            for (int x = 3; x < w - 3; x += 4) {
                bool negative = false;
                for (int j = -1; j <= 1; j++)
                    for (int i = -1; i <= 1; i++)
                        negative |= m[(y + j) * w + x + i] == '#';
                if (negative)
                    for (int j : {-1, 1})
                        for (int i : {-1, 1})
                            forbid[(y + j) * w + x + i] = 1;
            }
    }
};
