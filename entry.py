"""Railway designer: python entry.py city.json network.json

Simulated annealing over a free-form network (fixed peaks + free nodes, straight links), minimising track km
subject to three targets: people within 1 km, mean detour over peak pairs, share of track that is a cut-off risk.
Coverage is exact and incremental; detour is tracked by an upper bound (path loads) and made exact at refreshes.
Fixed seeds, fixed step counts. Two seeds run in two processes; the shortest feasible network wins.
"""
import json, math, os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from collections import namedtuple
import numpy as np
from numba import njit

STEPS = int(os.environ.get("RAIL_STEPS", 30_000_000))   # annealing steps per seed
SEEDS = (11, 23)
R = 0.9995                    # km; just under 1 so the checker's 50 m sampling can't lose a cell
NODE = float(os.environ.get('RAIL_NODE', 1.5))
T0 = float(os.environ.get('RAIL_T0', 0.25)); T1 = float(os.environ.get('RAIL_T1', 0.02))
MAXN, MAXE, MAXD, HALF = 4000, 6000, 8, 29.99


from targets import targets

# ---------------------------------------------------------------- state
S = namedtuple("S", "X deg adj alive nfree ea eb el load typ ealive efree F I cx cw cnt ry rs bins W D "
                    "disc low par pe sub stack it q1 q2 h ha hb core")
L_, DET, CUT, LC, LD, LK, TC, TD, TK, POP, WT, EP = range(12)          # F: km, detour, cut km, multipliers, targets
COV, NN, NE, NF, EF, HARD, HI, EHI = range(8)                       # I: covered people, live nodes/links, free lists
BIN = 0.25


def make_state(people, peaks, tg):
    P = np.array(people, float); K = np.array(peaks, float); k = len(K)
    o = np.lexsort((P[:, 0], P[:, 1])); P = P[o]
    ry, rs = np.unique(P[:, 1], return_index=True); rs = np.append(rs, len(P))
    nb = int(66 / BIN) + 2; bins = np.zeros((len(ry), nb), np.int64)
    for r in range(len(ry)):
        bins[r] = rs[r] + np.searchsorted(P[rs[r]:rs[r + 1], 0], np.arange(nb) * BIN - 33)
    d = np.hypot(K[:, None, 0] - K[None, :, 0], K[:, None, 1] - K[None, :, 1]) + np.eye(k)
    w = np.array(tg.get("weights", np.ones(k)), float)             # optional: chance that each peak counts
    W = np.outer(w, w) * (1 - np.eye(k)); W = W / W.sum() / d      # full symmetric matrix; sum(W * dist) is the mean
    X = np.zeros((MAXN, 2)); X[:k] = K
    z = lambda n, t=np.int64: np.zeros(n, t)
    cw = np.round(P[:, 2] * 10).astype(np.int64)
    F = np.zeros(16); I = z(16)
    F[TC], F[TD], F[TK], F[POP] = tg["people"], tg["detour"], tg["cutoff"], cw.sum()
    F[WT] = W.sum()
    alive = z(MAXN); alive[:k] = 1
    s = S(X, z(MAXN), z((MAXN, MAXD)), alive, np.arange(MAXN - 1, -1, -1), z(MAXE), z(MAXE), z(MAXE, float),
          z(MAXE, float), z(MAXE), z(MAXE), np.arange(MAXE - 1, -1, -1), F, I, P[:, 0].copy(), cw, z(len(P)),
          ry, rs, bins, W, np.zeros((k, k)),
          z(MAXN), z(MAXN), z(MAXN), z(MAXN), z(MAXN), z(MAXN), z(MAXN), z(MAXN, float), z(MAXN, float),
          z(MAXN), z(MAXE, float), z(MAXE), z(MAXN))
    I[NN], I[NF], I[EF], I[HI] = k, MAXN - k, MAXE, k
    return s


@njit
def scan(s, a, b, sg):
    ax, ay, bx, by = s.X[a, 0], s.X[a, 1], s.X[b, 0], s.X[b, 1]
    dx, dy = bx - ax, by - ay; L = math.sqrt(dx * dx + dy * dy)
    ux, uy = (dx / L, dy / L) if L > 1e-12 else (1.0, 0.0)
    lo, hi = min(ay, by) - R, max(ay, by) + R
    r = np.searchsorted(s.ry, lo); c = 0
    while r < len(s.ry) and s.ry[r] <= hi:
        y = s.ry[r]; xl, xr = 1e9, -1e9
        t = y - ay
        if abs(t) <= R:
            h = math.sqrt(R * R - t * t); xl = ax - h; xr = ax + h
        v = y - by
        if abs(v) <= R:
            h = math.sqrt(R * R - v * v); xl = min(xl, bx - h); xr = max(xr, bx + h)
        p, q = -1e9, 1e9; ok = True
        if abs(ux) > 1e-9:
            m, n = -t * uy / ux, (L - t * uy) / ux
            p = max(p, min(m, n)); q = min(q, max(m, n))
        elif not (0 <= t * uy <= L):
            ok = False
        if abs(uy) > 1e-9:
            m, n = (t * ux - R) / uy, (t * ux + R) / uy
            p = max(p, min(m, n)); q = min(q, max(m, n))
        elif abs(t * ux) > R:
            ok = False
        if ok and p <= q:
            xl = min(xl, ax + p); xr = max(xr, ax + q)
        if xl <= xr:
            i = s.bins[r, int((xl + 33) / BIN)]; e = s.rs[r + 1]
            while i < e and s.cx[i] < xl:
                i += 1
            while i < e and s.cx[i] <= xr:
                if sg > 0:
                    if s.cnt[i] == 0:
                        c += s.cw[i]
                    s.cnt[i] += 1
                else:
                    s.cnt[i] -= 1
                    if s.cnt[i] == 0:
                        c -= s.cw[i]
                i += 1
        r += 1
    s.I[COV] += c


@njit
def dist(s, a, b):
    return math.sqrt((s.X[a, 0] - s.X[b, 0]) ** 2 + (s.X[a, 1] - s.X[b, 1]) ** 2)


@njit
def add_edge(s, a, b, load, typ):
    s.I[EF] -= 1; e = s.efree[s.I[EF]]
    l = dist(s, a, b)
    s.ea[e] = a; s.eb[e] = b; s.el[e] = l; s.load[e] = load; s.typ[e] = typ; s.ealive[e] = 1
    s.adj[a, s.deg[a]] = e; s.deg[a] += 1; s.adj[b, s.deg[b]] = e; s.deg[b] += 1
    s.F[L_] += l; s.F[DET] += load * l; s.I[NE] += 1
    if typ == 2:
        s.F[CUT] += l
    if e >= s.I[EHI]:
        s.I[EHI] = e + 1
    scan(s, a, b, 1)
    return e


@njit
def rem_edge(s, e):
    a, b = s.ea[e], s.eb[e]
    for v in (a, b):
        d = s.deg[v]
        for i in range(d):
            if s.adj[v, i] == e:
                s.adj[v, i] = s.adj[v, d - 1]; break
        s.deg[v] = d - 1
    l = s.el[e]
    s.F[L_] -= l; s.F[DET] -= s.load[e] * l; s.I[NE] -= 1
    if s.typ[e] == 2:
        s.F[CUT] -= l
    s.ealive[e] = 0; s.efree[s.I[EF]] = e; s.I[EF] += 1
    scan(s, a, b, -1)


@njit
def new_node(s, x, y):
    s.I[NF] -= 1; v = s.nfree[s.I[NF]]
    s.X[v, 0] = min(HALF, max(-HALF, x)); s.X[v, 1] = min(HALF, max(-HALF, y))
    s.alive[v] = 1; s.deg[v] = 0; s.I[NN] += 1
    if v >= s.I[HI]:
        s.I[HI] = v + 1
    return v


@njit
def kill_node(s, v):
    s.alive[v] = 0; s.nfree[s.I[NF]] = v; s.I[NF] += 1; s.I[NN] -= 1


@njit
def energy(s):
    F = s.F
    g = F[TC] - s.I[COV] / F[POP]; d = F[DET] - F[TD]; c = F[CUT] - F[TK] * F[L_]
    if s.I[HARD]:
        g = max(g + 0.0002, 0.0); d = max(d + 0.0005, 0.0); c = max(c + 0.0003 * F[L_], 0.0)
    return F[L_] + F[EP] * s.I[NE] + F[LC] * g + F[LD] * d + F[LK] * c


@njit
def classify(s, k):
    """Bridges from a DFS at peak 0. typ: 0 on a loop, 1 dangling (no peak beyond), 2 cut-off risk. False if split."""
    disc, low, par, pe, sub, st, it = s.disc, s.low, s.par, s.pe, s.sub, s.stack, s.it
    for v in range(s.I[HI]):
        disc[v] = 0
    n = 1; disc[0] = 1; low[0] = 1; par[0] = -1; pe[0] = -1; sub[0] = 1; it[0] = 0; st[0] = 0; top = 1; cut = 0.0
    while top:
        v = st[top - 1]
        if it[v] < s.deg[v]:
            e = s.adj[v, it[v]]; it[v] += 1
            if e == pe[v]:
                continue
            u = s.ea[e] + s.eb[e] - v
            if disc[u] == 0:
                n += 1; disc[u] = n; low[u] = n; par[u] = v; pe[u] = e; it[u] = 0; sub[u] = 1 if u < k else 0
                st[top] = u; top += 1
            else:
                s.typ[e] = 0
                if disc[u] < low[v]:
                    low[v] = disc[u]
        else:
            top -= 1
            if top:
                p = par[v]; e = pe[v]
                if low[v] > disc[p]:
                    if 0 < sub[v] < k:
                        s.typ[e] = 2; cut += s.el[e]
                    else:
                        s.typ[e] = 1
                else:
                    s.typ[e] = 0
                    if low[v] < low[p]:
                        low[p] = low[v]
                sub[p] += sub[v]
    s.F[CUT] = cut
    return n == s.I[NN]


@njit
def push(h, ha, n, key, v):
    i = n
    while i > 0:
        p = (i - 1) >> 1
        if h_key(ha, p) <= key:
            break
        ha[i] = ha[p]; h[i] = h[p]; i = p
    ha[i] = key; h[i] = v
    return n + 1


@njit
def h_key(ha, p):
    return ha[p]


@njit
def pop(h, ha, n):
    n -= 1; key = ha[n]; v = h[n]; i = 0
    while True:
        c = 2 * i + 1
        if c >= n:
            break
        if c + 1 < n and ha[c + 1] < ha[c]:
            c += 1
        if ha[c] >= key:
            break
        ha[i] = ha[c]; h[i] = h[c]; i = c
    ha[i] = key; h[i] = v
    return n


@njit
def dijkstra(s, src, dst, q, limit):
    """Distances from src into q (stops at dst). Parent links in s.pe."""
    for v in range(s.I[HI]):
        q[v] = 1e18
    q[src] = 0; s.pe[src] = -1; n = push(s.hb, s.ha, 0, 0.0, src)
    while n:
        d, v = s.ha[0], s.hb[0]; n = pop(s.hb, s.ha, n)
        if d > q[v]:
            continue
        if v == dst or d > limit:
            break
        for i in range(s.deg[v]):
            e = s.adj[v, i]; u = s.ea[e] + s.eb[e] - v; w = d + s.el[e]
            if w < q[u]:
                q[u] = w; s.pe[u] = e; n = push(s.hb, s.ha, n, w, u)
    return q[dst] if dst >= 0 else 0.0


@njit
def refresh(s, k):
    """Exact lengths, detour, loads and bridge types. Dijkstra runs on the graph with chains contracted."""
    ok = classify(s, k)
    hi = s.I[HI]; F = s.F; tot = 0.0; cut = 0.0
    cd = np.zeros(hi, np.int64)
    for e in range(s.I[EHI]):
        if s.ealive[e]:
            tot += s.el[e]; s.load[e] = 0
            if s.typ[e] != 1:
                cd[s.ea[e]] += 1; cd[s.eb[e]] += 1
            if s.typ[e] == 2:
                cut += s.el[e]
    F[L_] = tot; F[CUT] = cut
    idx = -np.ones(hi, np.int64); m = 0
    for v in range(hi):
        if s.alive[v] and (v < k or cd[v] >= 3):
            idx[v] = m; s.core[m] = v; m += 1
    # chains
    cu = np.empty(m * MAXD, np.int64); cv = np.empty(m * MAXD, np.int64); cl = np.empty(m * MAXD); fe = np.empty(m * MAXD, np.int64)
    start = np.zeros(m + 1, np.int64); c = 0
    for i in range(m):
        h = s.core[i]; start[i] = c
        for j in range(s.deg[h]):
            e = s.adj[h, j]
            if s.typ[e] == 1:
                continue
            fe[c] = e; v = h; l = 0.0
            while True:
                l += s.el[e]; v = s.ea[e] + s.eb[e] - v
                if idx[v] >= 0:
                    break
                for t in range(s.deg[v]):
                    f = s.adj[v, t]
                    if f != e and s.typ[f] != 1:
                        e = f; break
            cu[c] = i; cv[c] = idx[v]; cl[c] = l; c += 1
    start[m] = c
    ld = np.zeros(c); q = np.empty(m); pc = np.empty(m, np.int64); order = np.empty(m, np.int64); w = np.empty(m)
    det = 0.0
    for src in range(k):
        for i in range(m):
            q[i] = 1e18; w[i] = 0.0
        q[src] = 0; pc[src] = -1; n = push(s.hb, s.ha, 0, 0.0, src); no = 0
        while n:
            d, v = s.ha[0], s.hb[0]; n = pop(s.hb, s.ha, n)
            if d > q[v]:
                continue
            order[no] = v; no += 1
            for i in range(start[v], start[v + 1]):
                x = d + cl[i]
                if x < q[cv[i]]:
                    q[cv[i]] = x; pc[cv[i]] = i; n = push(s.hb, s.ha, n, x, cv[i])
        for j in range(k):
            s.D[src, j] = q[j]; w[j] = s.W[src, j]; det += w[j] * q[j]
        for i in range(no - 1, 0, -1):
            v = order[i]; ld[pc[v]] += w[v]; w[cu[pc[v]]] += w[v]
    for i in range(c):
        if ld[i] == 0:
            continue
        v = s.core[cu[i]]; e = fe[i]
        while True:
            s.load[e] += ld[i]; v = s.ea[e] + s.eb[e] - v
            if idx[v] >= 0:
                break
            for t in range(s.deg[v]):
                f = s.adj[v, t]
                if f != e and s.typ[f] != 1:
                    e = f; break
    F[DET] = det
    return ok


@njit
def adjacent(s, a, b):
    for i in range(s.deg[a]):
        e = s.adj[a, i]
        if s.ea[e] + s.eb[e] == a + b:
            return True
    return False


@njit
def rnode(s):
    while True:
        v = np.random.randint(0, s.I[HI])
        if s.alive[v]:
            return v


@njit
def redge(s):
    while True:
        e = np.random.randint(0, s.I[EHI])
        if s.ealive[e]:
            return e


@njit
def near_node(s, x, y, r, a, b):
    """A random live node within r of (x, y), other than a and b."""
    n = 0; pick = -1
    for v in range(s.I[HI]):
        if s.alive[v] and v != a and v != b:
            dx = s.X[v, 0] - x; dy = s.X[v, 1] - y
            if dx * dx + dy * dy < r * r:
                n += 1
                if np.random.random() * n < 1:
                    pick = v
    return pick


@njit
def near_link(s, x, y, r, a, e0):
    """Split a random link within r of (x, y) at its nearest point; not e0 and not one ending at a. Returns the new node or -1."""
    n = 0; pick = -1; pt = 0.0
    for e in range(s.I[EHI]):
        if s.ealive[e] and e != e0 and s.ea[e] != a and s.eb[e] != a and s.el[e] > 0.3:
            ax, ay = s.X[s.ea[e], 0], s.X[s.ea[e], 1]; dx, dy = s.X[s.eb[e], 0] - ax, s.X[s.eb[e], 1] - ay
            t = ((x - ax) * dx + (y - ay) * dy) / (s.el[e] * s.el[e])
            if 0.03 < t < 0.97:
                px = ax + t * dx - x; py = ay + t * dy - y
                if px * px + py * py < r * r:
                    n += 1
                    if np.random.random() * n < 1:
                        pick = e; pt = t
    if pick < 0:
        return -1
    e = pick; a, b, ld, ty = s.ea[e], s.eb[e], s.load[e], s.typ[e]
    v = new_node(s, s.X[a, 0] + pt * (s.X[b, 0] - s.X[a, 0]), s.X[a, 1] + pt * (s.X[b, 1] - s.X[a, 1]))
    rem_edge(s, e); add_edge(s, a, v, ld, ty); add_edge(s, v, b, ld, ty)
    return v


@njit
def unsplit(s, v):
    e, f = s.adj[v, 0], s.adj[v, 1]; a, b = s.ea[e] + s.eb[e] - v, s.ea[f] + s.eb[f] - v
    ld, ty = s.load[e], s.typ[e]
    rem_edge(s, f); rem_edge(s, e); add_edge(s, a, b, ld, ty); kill_node(s, v)


@njit
def reach():
    """How far a new link may look: mostly close by, sometimes far."""
    return 0.8 * math.exp(np.random.random() * 2.7)


@njit
def uncross(s):
    """Two links that cross get a shared node: same track, never worse on any test."""
    done = 0
    for e in range(s.I[EHI]):
        f = e + 1
        while f < s.I[EHI]:
            if s.ealive[e] and s.ealive[f] and s.I[EF] > 40:
                a, b, c, d = s.ea[e], s.eb[e], s.ea[f], s.eb[f]
                if a != c and a != d and b != c and b != d:
                    ax, ay = s.X[a]; bx, by = s.X[b]; cx, cy = s.X[c]; dx, dy = s.X[d]
                    if max(ax, bx) > min(cx, dx) and max(cx, dx) > min(ax, bx) and max(ay, by) > min(cy, dy) and max(cy, dy) > min(ay, by):
                        den = (bx - ax) * (dy - cy) - (by - ay) * (dx - cx)
                        if abs(den) > 1e-9:
                            t = ((cx - ax) * (dy - cy) - (cy - ay) * (dx - cx)) / den
                            u = ((cx - ax) * (by - ay) - (cy - ay) * (bx - ax)) / den
                            if 0.001 < t < 0.999 and 0.001 < u < 0.999 and s.I[NF] > 10:
                                v = new_node(s, ax + t * (bx - ax), ay + t * (by - ay))
                                le, lf = s.load[e], s.load[f]; te, tf = s.typ[e], s.typ[f]
                                rem_edge(s, f); rem_edge(s, e)
                                add_edge(s, a, v, le, te); add_edge(s, v, b, le, te)
                                add_edge(s, c, v, lf, tf); add_edge(s, v, d, lf, tf); done += 1
            f += 1
    return done


@njit
def gap(s, k, a, b, thr):
    d0, c0 = s.F[DET], s.F[CUT]; dab = dijkstra(s, a, b, s.q1, 1e17)
    l = dist(s, a, b)
    e = add_edge(s, a, b, 0.0, 0); s.F[CUT] = 0.0; s.F[DET] = d0 - s.F[WT] * max(0.0, dab - l)
    gain = 0.0
    if energy(s) <= thr:
        s.F[DET] = d0
        classify(s, k)
        if s.F[LD] > 0:
            rem = s.deg[a]                            # distances without the new link
            s.deg[a] -= 1; s.deg[b] -= 1
            dijkstra(s, a, -1, s.q1, 1e17); dijkstra(s, b, -1, s.q2, 1e17)
            s.deg[a] += 1; s.deg[b] += 1
            for i in range(k):
                for j in range(i):
                    z = s.D[i, j] - l - min(s.q1[i] + s.q2[j], s.q2[i] + s.q1[j])
                    if z > 0:
                        gain += 2 * z * s.W[i, j]
            s.F[DET] = d0 - gain
        if energy(s) <= thr:
            return 2
    s.F[DET] = d0
    rem_edge(s, e); classify(s, k); s.F[CUT] = c0
    return 0


@njit
def rewire(s, k, e, a, b, c, thr):
    ld, ty, l = s.load[e], s.typ[e], s.el[e]; c0, d0 = s.F[CUT], s.F[DET]
    rem_edge(s, e); f = add_edge(s, a, c, 0.0, 0); s.F[DET] = d0; s.F[CUT] = 0.0
    if energy(s) <= thr:
        if classify(s, k) and energy(s) <= thr:
            if ld <= 0:
                return 2
            dab = dijkstra(s, a, b, s.q1, 1e17); s.F[DET] = d0 + ld * (dab - l)
            if energy(s) <= thr:
                v = b
                while v != a:
                    g = s.pe[v]; s.load[g] += ld; v = s.ea[g] + s.eb[g] - v
                return 2
    rem_edge(s, f); add_edge(s, a, b, ld, ty); classify(s, k); s.F[DET] = d0; s.F[CUT] = c0
    return 0


@njit
def step(s, k, T):
    """One proposal. Returns 0 rejected, 1 accepted, 2 accepted and the loads need a refresh."""
    X = s.X; E0 = energy(s); thr = E0 - T * math.log(np.random.random() + 1e-300)
    u = np.random.random()
    if s.I[NF] < 20 or s.I[EF] < 40:
        u = 0.6
    if u < 0.52:                                        # move a node
        v = rnode(s)
        if v < k:
            return 0
        sg = 0.03 * math.exp(np.random.random() * 3.4)
        ox, oy = X[v, 0], X[v, 1]
        nx, ny = ox + sg * np.random.normal(), oy + sg * np.random.normal()
        if abs(nx) > HALF or abs(ny) > HALF:
            return 0
        d = s.deg[v]
        for i in range(d):
            e = s.adj[v, i]; scan(s, s.ea[e], s.eb[e], -1)
        l0, d0, c0 = s.F[L_], s.F[DET], s.F[CUT]
        for rnd in range(2):
            X[v, 0] = nx; X[v, 1] = ny
            for i in range(d):
                e = s.adj[v, i]; scan(s, s.ea[e], s.eb[e], 1)
                l = dist(s, s.ea[e], s.eb[e]); z = l - s.el[e]; s.el[e] = l
                s.F[L_] += z; s.F[DET] += z * s.load[e]
                if s.typ[e] == 2:
                    s.F[CUT] += z
            if rnd == 0:
                if energy(s) <= thr:
                    return 1
                for i in range(d):
                    e = s.adj[v, i]; scan(s, s.ea[e], s.eb[e], -1)
                nx, ny = ox, oy
        s.F[L_], s.F[DET], s.F[CUT] = l0, d0, c0
        return 0
    if u < 0.60:                                        # bend a link
        e = redge(s)
        if s.el[e] < 0.3:
            return 0
        a, b, ld, ty = s.ea[e], s.eb[e], s.load[e], s.typ[e]
        t = 0.15 + 0.7 * np.random.random(); w = np.random.normal() * 0.35
        dx, dy = X[b, 0] - X[a, 0], X[b, 1] - X[a, 1]
        v = new_node(s, X[a, 0] + t * dx - w * dy, X[a, 1] + t * dy + w * dx)
        rem_edge(s, e); e1 = add_edge(s, a, v, ld, ty); e2 = add_edge(s, v, b, ld, ty)
        if energy(s) <= thr:
            return 1
        rem_edge(s, e2); rem_edge(s, e1); add_edge(s, a, b, ld, ty); kill_node(s, v)
        return 0
    if u < 0.74:                                        # contract a link: drops leaves, bends and short stubs
        e = redge(s); a, b = s.ea[e], s.eb[e]
        if np.random.random() < 0.5:
            a, b = b, a
        if a < k:
            a, b = b, a
        if a < k or s.deg[a] + s.deg[b] - 2 > MAXD:
            return 0
        d = s.deg[a]
        for i in range(d):
            f = s.adj[a, i]
            if f != e and adjacent(s, s.ea[f] + s.eb[f] - a, b):
                return 0
        if d > 2 and s.el[e] > 1.5:
            return 0
        ov = np.empty(MAXD, np.int64); ol = np.empty(MAXD); ot = np.empty(MAXD, np.int64); m = 0
        ol0, ot0 = s.load[e], s.typ[e]
        rem_edge(s, e)
        while s.deg[a]:
            f = s.adj[a, 0]; ov[m] = s.ea[f] + s.eb[f] - a; ol[m] = s.load[f]; ot[m] = s.typ[f]; m += 1; rem_edge(s, f)
        for i in range(m):
            add_edge(s, ov[i], b, ol[i], ot[i])
        if energy(s) <= thr:
            kill_node(s, a); return 1
        for i in range(m):
            rem_edge(s, s.adj[b, s.deg[b] - 1])
        for i in range(m):
            add_edge(s, ov[i], a, ol[i], ot[i])
        add_edge(s, a, b, ol0, ot0)
        return 0
    if u < 0.80:                                        # spur from a node, towards uncovered people half of the time
        if np.random.random() < 0.5:
            v = rnode(s); r = 0.3 + 1.5 * np.random.random(); t = np.random.random() * 2 * math.pi
            x, y = X[v, 0] + r * math.cos(t), X[v, 1] + r * math.sin(t)
        else:
            c = np.random.randint(0, len(s.cx))
            if s.cnt[c] > 0:
                return 0
            x = s.cx[c]; y = s.ry[np.searchsorted(s.rs, c, side="right") - 1]; bd = 9.0; v = -1
            for j in range(s.I[HI]):
                if s.alive[j]:
                    d = (X[j, 0] - x) ** 2 + (X[j, 1] - y) ** 2
                    if d < bd:
                        bd = d; v = j
            if v < 0:
                return 0
            bd = math.sqrt(bd); f = min(1.0, max(0.05, bd - np.random.random()) / bd)
            x, y = X[v, 0] + f * (x - X[v, 0]), X[v, 1] + f * (y - X[v, 1])
        if s.deg[v] >= MAXD:
            return 0
        w = new_node(s, x, y); e = add_edge(s, v, w, 0.0, 1)
        if energy(s) <= thr:
            return 1
        rem_edge(s, e); kill_node(s, w)
        return 0
    if u < 0.84:                                        # spur from the middle of a link
        e = redge(s)
        if s.el[e] < 0.3:
            return 0
        a, b, ld, ty = s.ea[e], s.eb[e], s.load[e], s.typ[e]; t = 0.1 + 0.8 * np.random.random()
        r = (0.3 + 1.7 * np.random.random()) * (1 if np.random.random() < 0.5 else -1) / s.el[e]
        dx, dy = X[b, 0] - X[a, 0], X[b, 1] - X[a, 1]; g = np.random.normal() * 0.3 * r
        v = new_node(s, X[a, 0] + t * dx, X[a, 1] + t * dy)
        w = new_node(s, X[v, 0] - r * dy + g * dx, X[v, 1] + r * dx + g * dy)
        rem_edge(s, e); e1 = add_edge(s, a, v, ld, ty); e2 = add_edge(s, v, b, ld, ty); e3 = add_edge(s, v, w, 0.0, 1)
        if energy(s) <= thr:
            return 1
        rem_edge(s, e3); rem_edge(s, e2); rem_edge(s, e1); add_edge(s, a, b, ld, ty); kill_node(s, w); kill_node(s, v)
        return 0
    if u < 0.89:                                        # Steiner split: two links of v share a stem
        v = rnode(s); d = s.deg[v]
        if d < 2 or (d == 2 and v >= k):
            return 0
        i = np.random.randint(0, d); j = np.random.randint(0, d - 1); j += j >= i
        e, f = s.adj[v, i], s.adj[v, j]; a, b = s.ea[e] + s.eb[e] - v, s.ea[f] + s.eb[f] - v
        g = 0.05 + 0.6 * np.random.random(); h = np.random.random()
        x = X[v, 0] + g * (h * X[a, 0] + (1 - h) * X[b, 0] - X[v, 0]); y = X[v, 1] + g * (h * X[a, 1] + (1 - h) * X[b, 1] - X[v, 1])
        la, lb, ta, tb = s.load[e], s.load[f], s.typ[e], s.typ[f]
        c0 = s.F[CUT]
        rem_edge(s, e); rem_edge(s, f); w = new_node(s, x, y)
        e1 = add_edge(s, a, w, la, 0); e2 = add_edge(s, b, w, lb, 0); e3 = add_edge(s, v, w, la + lb, 0)
        s.F[CUT] = 0.0
        if energy(s) <= thr:
            classify(s, k)
            if energy(s) <= thr:
                return 1
        rem_edge(s, e1); rem_edge(s, e2); rem_edge(s, e3); kill_node(s, w)
        add_edge(s, a, v, la, ta); add_edge(s, b, v, lb, tb)
        classify(s, k); s.F[CUT] = c0
        return 0
    if u < 0.93:                                        # close a gap
        a = rnode(s)
        if s.deg[a] >= MAXD:
            return 0
        if np.random.random() < 0.5:
            b = near_link(s, X[a, 0], X[a, 1], reach(), a, -1)
            if b < 0:
                return 0
            r = gap(s, k, a, b, thr)
            if r == 0:
                unsplit(s, b)
            return r
        b = near_node(s, X[a, 0], X[a, 1], reach(), a, a)
        if b < 0 or s.deg[b] >= MAXD or adjacent(s, a, b):
            return 0
        return gap(s, k, a, b, thr)
    e = redge(s); a, b = s.ea[e], s.eb[e]; ld, ty, l = s.load[e], s.typ[e], s.el[e]
    c0, d0 = s.F[CUT], s.F[DET]
    if u < 0.96:                                        # open a loop
        if ty != 0:
            return 0
        rem_edge(s, e); s.F[DET] = d0
        if energy(s) <= thr:
            classify(s, k); s.F[DET] = d0
            if energy(s) <= thr:
                if ld <= 0:
                    return 1
                dab = dijkstra(s, a, b, s.q1, 1e17); s.F[DET] = d0 + ld * (dab - l)
                if energy(s) <= thr:
                    v = b
                    while v != a:
                        f = s.pe[v]; s.load[f] += ld; v = s.ea[f] + s.eb[f] - v
                    return 2
        add_edge(s, a, b, ld, ty); classify(s, k); s.F[DET] = d0; s.F[CUT] = c0
        return 0
    if np.random.random() < 0.5:                        # rewire one end of a link
        a, b = b, a
    z = b if np.random.random() < 0.6 else a             # look near the old end, or near the kept end
    if np.random.random() < 0.5:
        c = near_link(s, X[z, 0], X[z, 1], reach(), a, e)
        if c < 0:
            return 0
        r = rewire(s, k, e, a, b, c, thr)
        if r == 0:
            unsplit(s, c)
        return r
    c = near_node(s, X[z, 0], X[z, 1], reach(), a, b)
    if c < 0 or s.deg[c] >= MAXD or adjacent(s, a, c):
        return 0
    return rewire(s, k, e, a, b, c, thr)


@njit
def anneal(s, k, steps, seed, T0, T1, every, bX, bE, log):
    np.random.seed(seed)
    F = s.F; refresh(s, k); F[LC] = 500.0; F[LD] = 60.0; F[LK] = 0.5
    best = 1e18; bn = 0; since = 0; dirty = False; nr = 0; soft = int(steps * 0.85); li = 0
    aL = aC = aD = 0.0
    for it in range(steps):
        fr = it / steps
        if it < soft:
            T = T0 * (T1 / T0) ** (it / soft)
        else:
            if s.I[HARD] == 0:
                s.I[HARD] = 1; F[LC] *= 2.0; F[LD] = max(3 * F[LD], 100.0); F[LK] = max(3 * F[LK], 1.0)
            T = T1 * (1 - (it - soft) / (steps - soft)) + 1e-4
        F[EP] = NODE * T + 0.003                          # tidy-up cost: stops useless nodes multiplying while hot
        r = step(s, k, T); since += 1
        if r == 2:
            dirty = True
        if (dirty and since > every // 4) or since >= every:
            nr += 1
            if nr % 40 == 0:
                uncross(s)
            refresh(s, k); since = 0; dirty = False
            cov = s.I[COV] / F[POP]; ck = F[CUT] / F[L_]
            if s.I[HARD] == 0:
                eta = 0.02
                F[LC] = min(1e5, max(50.0, F[LC] * math.exp(eta * max(-1.0, min(1.0, (F[TC] - cov) / 0.01)))))
                F[LD] = min(5e4, max(1.0, F[LD] * math.exp(eta * max(-1.0, min(1.0, (F[DET] - F[TD]) / 0.02)))))
                F[LK] = min(20., max(0.01, F[LK] * math.exp(eta * max(-1.0, min(1.0, (ck - F[TK]) / 0.02)))))
            elif cov >= F[TC] and F[DET] <= F[TD] and ck <= F[TK]:
                if F[L_] < best:
                    best = F[L_]; bX[:] = s.X; bn = 0
                    for e in range(s.I[EHI]):
                        if s.ealive[e]:
                            bE[bn, 0] = s.ea[e]; bE[bn, 1] = s.eb[e]; bn += 1
            if s.I[HARD] and nr % 20 == 0:               # still short of a target: push harder
                if cov < F[TC]: F[LC] *= 1.3
                if F[DET] > F[TD]: F[LD] *= 1.3
                if ck > F[TK]: F[LK] *= 1.3
        if it % (steps // 20) == 0 and li < 20:
            log[li, 0] = T; log[li, 1] = F[L_]; log[li, 2] = s.I[COV] / F[POP]; log[li, 3] = F[DET]; log[li, 4] = F[CUT] / F[L_]
            log[li, 5] = F[LC]; log[li, 6] = F[LD]; log[li, 7] = F[LK]; log[li, 8] = s.I[NN]; log[li, 9] = s.I[NE]; li += 1
    return best, bn


def mst(K):
    d = np.hypot(K[:, None, 0] - K[None, :, 0], K[:, None, 1] - K[None, :, 1]); k = len(K)
    inn = [0]; out = []
    while len(inn) < k:
        o = [j for j in range(k) if j not in inn]
        sub = d[np.ix_(inn, o)]; i, j = np.unravel_index(np.argmin(sub), sub.shape)
        out.append((inn[i], o[j])); inn.append(o[j])
    return out


def solve(city, tg, seed, steps=STEPS, verbose=False):
    K = np.array(city["peaks"], float); k = len(K)
    s = make_state(city["people"], city["peaks"], tg)
    for a, b in mst(K):
        add_edge(s, a, b, 0.0, 0)
    bX = np.zeros((MAXN, 2)); bE = np.zeros((MAXE, 2), np.int64); log = np.zeros((20, 10))
    best, m = anneal(s, k, steps, seed, T0, T1, 2000, bX, bE, log)
    if verbose:
        for r in log:
            print("  T%6.3f L%7.1f cov%.4f det%.4f cut%.4f  lam%7.0f %6.0f %5.2f  n%4d e%4d" % tuple(r), file=sys.stderr)
    if m == 0:                                            # no feasible network seen: hand back the last one
        E = [(int(s.ea[e]), int(s.eb[e])) for e in range(s.I[EHI]) if s.ealive[e]]; X = s.X
        best = 1e6 + float(s.F[L_])
    else:
        E = [(int(a), int(b)) for a, b in bE[:m]]; X = bX
    ids = list(range(k)) + sorted({v for e in E for v in e if v >= k}); new = {v: i for i, v in enumerate(ids)}
    nodes = [list(map(float, city["peaks"][i])) for i in range(k)] + [[round(float(q), 5) for q in X[v]] for v in ids[k:]]
    return float(best), {"nodes": nodes, "links": [[new[a], new[b]] for a, b in E], "peaks": list(range(k))}


def job(a):
    return solve(*a)


def main():
    city = json.load(open(sys.argv[1])); tg = targets(city)
    solve(city, tg, 1, 2000)                              # compile once, before the fork
    import multiprocessing as mp
    with mp.get_context("fork").Pool(2) as p:
        res = p.map(job, [(city, tg, sd) for sd in SEEDS], chunksize=1)
    best = min(res, key=lambda r: r[0])
    json.dump(best[1], open(sys.argv[2], "w"))


if __name__ == "__main__":
    main()
