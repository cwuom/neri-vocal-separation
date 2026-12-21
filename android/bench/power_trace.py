"""Read the android.power record of a perfetto trace, without third-party libraries."""
import sys, struct, collections

def varint(b, i):
    r = s = 0
    while True:
        c = b[i]; i += 1
        r |= (c & 127) << s; s += 7
        if c < 128: return r, i

def fields(b):
    i = 0
    while i < len(b):
        k, i = varint(b, i); f, w = k >> 3, k & 7
        if w == 0: v, i = varint(b, i)
        elif w == 1: v = b[i:i+8]; i += 8
        elif w == 2:
            n, i = varint(b, i); v = b[i:i+n]; i += n
        elif w == 5: v = b[i:i+4]; i += 4
        else: raise ValueError(w)
        yield f, v

def s64(v): return v - (1 << 64) if v >> 63 else v

def parse(path):
    rails, names, batt, cons = collections.defaultdict(list), {}, [], collections.defaultdict(list)
    for f, p in fields(open(path, 'rb').read()):
        if f != 1: continue
        ts = None; parts = []
        for g, v in fields(p):
            if g == 8: ts = v
            elif g in (38, 40, 97): parts.append((g, v))
        for g, v in parts:
            if g == 38:
                d = dict(fields(v)); batt.append((ts, s64(d.get(3, 0)), s64(d.get(1, 0)), d.get(7)))
            elif g == 40:
                for h, x in fields(v):
                    if not isinstance(x, bytes): continue
                    d = dict(fields(x))
                    if h == 1: names[d.get(1, 0)] = d.get(2, b'').decode()
                    elif h == 2: rails[d.get(1, 0)].append((d.get(2, 0), d.get(3, 0)))
            else:
                d = dict(fields(v)); 
                if 3 in d: cons[d.get(2, 0)].append((ts, d[3]))
    return rails, names, batt, cons

if __name__ == '__main__':
    rails, names, batt, cons = parse(sys.argv[1])
    for k in sorted(rails):
        r = rails[k]; dt = (r[-1][0] - r[0][0]) / 1000
        print(k, names.get(k), 'n', len(r), f'{dt:.1f}s', 'avg mW', round((r[-1][1] - r[0][1]) / 1000 / dt, 1) if dt else '-', 'updates', len({e for _, e in r}))
    print('consumers', {k: (len(v), v[0], v[-1]) for k, v in cons.items()})
    print('battery n', len(batt), batt[:2], batt[-1:], 'distinct currents', len({b[1] for b in batt}))
