#!/usr/bin/env python3
"""Per-op mdev breakdown from GGML_HEXAGON_PROFILE=3 logs (1c and Nc).

For the last graph (opbatch) of each log, every op on every NSP is split into
  flush  : L2FLUSH on thread 0 before the barrier (htp_tensor_flush_all)
  fence  : FENCE   on thread 0 (htp_mdev_group_barrier wait)
  exec   : the rest of the op's cycles
and aggregated per op class (opcode + dst name with the layer index removed).

Fence at op i is the barrier latency plus the imbalance of op i-1 (+ flush i):
  base(i)   = min_n fence_n(i)            -> charged to op i as "barrier"
  caused(i) = mean_n fence_n(i+1) - base(i+1) -> charged to op i as "imbalance"

Usage: mdev-profile-analyze.py <one-core.log[.gz|.part*]> <multi-core.log...> [--top N]
       mdev-profile-analyze.py --select decode [<one-core-tg.log>] <tg.log...> [--top N]
  --select decode: TG bench logs (--hex-profile-tg 3). Keeps the batches with no
  MUL_MAT of ne1 > 1, splits them into tokens at result_output, and reports per
  token DSP ms, gap ms (period - DSP: host + RPC, inflated by profile prints),
  batches/ops, and the per-op breakdown of the median token. A 1c log (single
  session) given first is the per-class reference for the logs after it.
Input can be pre-filtered with: grep -E 'profile-op|FENCE|L2FLUSH'
"""
import gzip, io, re, sys, glob, statistics as st
from collections import defaultdict, OrderedDict

WRAP = 1 << 32

def open_any(path):
    parts = sorted(glob.glob(path + '.part*')) if not glob.glob(path) else [path]
    if not parts:
        sys.exit(f'no such file: {path}')
    raw = b''.join(open(p, 'rb').read() for p in parts) if len(parts) > 1 else None
    if raw is not None:
        return io.TextIOWrapper(gzip.GzipFile(fileobj=io.BytesIO(raw)), errors='replace')
    p = parts[0]
    if p.endswith('.gz'):
        return io.TextIOWrapper(gzip.open(p, 'rb'), errors='replace')
    return open(p, errors='replace')

TAIL = re.compile(r'usec (\d+) cycles (\d+) start (\d+)')
MHZ = re.compile(r'mhz ([\d.]+)')

def parse(path):
    """-> {sess: [batch]} ; batch = {'ops': [...], 'ev': [...]}"""
    sess = defaultdict(list)
    with open_any(path) as f:
        for line in f:
            if 'profile-op' in line:
                tok = line.split(None, 3)
                s = tok[1]
                body = tok[3]
                if body.startswith('OPBATCH'):
                    m = TAIL.search(body); z = MHZ.search(body)
                    sess[s].append({'ops': [], 'ev': [], 'usec': int(m.group(1)) if m else 0,
                                    'start64': int(m.group(3)) if m else 0, 'mhz': float(z.group(1)) if z else 0.0})
                    continue
                if not sess[s]:
                    continue
                fl = body.split('|')
                m = TAIL.search(fl[-1])
                if not m:
                    continue
                names = fl[1]
                dst = names.split(' -> ')[-1].strip() if ' -> ' in names else names
                sess[s][-1]['ops'].append({
                    'op': fl[0], 'names': names, 'dst': dst, 'dims': fl[2], 'types': fl[3],
                    'kp': fl[5] if len(fl) > 6 else '',
                    'usec': int(m.group(1)), 'cyc': int(m.group(2)), 'start': int(m.group(3)) % WRAP})
            elif 'trace-evt' in line:
                tok = line.split()
                # ggml-hex: SESS trace-evt NAME: thread T info I start|stop CYC
                name = tok[3].rstrip(':')
                if name not in ('FENCE', 'L2FLUSH') or tok[5] != '0':
                    continue
                s = tok[1]
                if sess[s]:
                    sess[s][-1]['ev'].append((name, tok[8] == 'start', int(tok[9]) % WRAP))
    return sess

def rel(v, base):
    r = (v - base) % WRAP
    return r - WRAP if r > WRAP // 2 else r

def op_components(batch):
    """per op: flush, fence, exec cycles (thread 0)."""
    ops = batch['ops']
    if not ops:
        return []
    base = ops[0]['start']
    starts = [rel(o['start'], base) for o in ops]
    comp = [{'flush': 0, 'fence': 0} for _ in ops]
    open_ = {}
    import bisect
    # FENCE/L2FLUSH never nest on thread 0, so pair them by alternation: the
    # start/stop bit (0x8000) collides with high fence sequence numbers in
    # 'info', making later FENCE events all print as "stop".
    for name, _, c in batch['ev']:
        r = rel(c, base)
        if name not in open_:
            open_[name] = r
        elif name in open_:
            t0 = open_.pop(name)
            i = bisect.bisect_right(starts, t0) - 1
            if 0 <= i < len(ops) and t0 < starts[i] + ops[i]['cyc']:
                comp[i]['flush' if name == 'L2FLUSH' else 'fence'] += r - t0
    out = []
    for o, c in zip(ops, comp):
        k = o['usec'] / o['cyc'] if o['cyc'] else 0.0
        fl, fe = c['flush'] * k, c['fence'] * k
        out.append({**o, 'flush_us': fl, 'fence_us': fe, 'exec_us': max(0.0, o['usec'] - fl - fe)})
    return out

def cls(o):
    d = re.sub(r' \((view|permuted|copy[^)]*)\)', '', o['dst'])
    d = re.sub(r'-\d+$', '', d)
    d = re.sub(r'_l\d+$', '', d)
    d = re.sub(r'^node_\d+$', 'node', d)
    return f"{o['op']}:{d}"

def last_graph(sess):
    names = sorted(sess, key=lambda s: (s != 'HTP0', s))
    nb = min(len(sess[s]) for s in names)
    return names, [op_components(sess[s][nb - 1]) for s in names]

def fa_kv(ops):
    for o in ops:
        if o['op'].startswith('FLASH_ATTN'):
            dims = o['dims'].split(' x ')
            if len(dims) > 1:
                return dims[1].split(':')[1]
    return '?'

def analyze(p1, pn, top):
    s1 = parse(p1); _, g1 = last_graph(s1); g1 = g1[0]
    sn = parse(pn); names, gn = last_graph(sn)
    report(g1, gn, top)

def report(g1, gn, top):
    N = len(gn)
    n_ops = min(len(g) for g in gn)
    if g1 and len(g1) != n_ops:
        print(f'  note: 1c graph has {len(g1)} ops, {N}c has {n_ops}; matching by class')

    T1 = sum(o['usec'] for o in g1) if g1 else 0
    Tn = st.mean(sum(o['usec'] for o in g[:n_ops]) for g in gn)
    if g1:
        print(f'graph: {N}c, {n_ops} ops, FA n_kv {fa_kv(gn[0])};  1c {T1/1e3:.1f} ms  {N}c {Tn/1e3:.1f} ms  speedup {T1/Tn:.2f}x')
    else:
        print(f'graph: {N}c, {n_ops} ops, FA n_kv {fa_kv(gn[0])};  {N}c {Tn/1e3:.2f} ms (no 1c reference)')

    agg = OrderedDict()
    tot = defaultdict(float)
    for i in range(n_ops):
        ex = [g[i]['exec_us'] for g in gn]
        fl = [g[i]['flush_us'] for g in gn]
        fe = [g[i]['fence_us'] for g in gn]
        base = min(fe)
        caused = 0.0
        if i + 1 < n_ops:
            fe2 = [g[i + 1]['fence_us'] for g in gn]
            caused = st.mean(fe2) - min(fe2)
        o = gn[0][i]
        a = agg.setdefault(cls(o), defaultdict(float))
        a['n'] += 1
        a['exec'] += st.mean(ex); a['exec_max'] += max(ex)
        a['flush'] += st.mean(fl); a['barrier'] += base; a['imb'] += caused
        solo = N > 1 and max(ex) > 2 and sorted(ex)[-2] < 0.1 * max(ex)
        a['solo'] += 1 if solo else 0
        tot['solo'] += max(ex) if solo else 0
        a['ex0'] += ex[0]
        tot['exec'] += st.mean(ex); tot['flush'] += st.mean(fl); tot['barrier'] += base; tot['imb'] += caused
    c1 = defaultdict(float)
    for o in g1 or []:
        c1[cls(o)] += o['exec_us'] + o['flush_us'] + o['fence_us']

    acc = tot['exec'] + tot['flush'] + tot['barrier'] + tot['imb']
    print(f'  {N}c time split: exec {tot["exec"]/1e3:.1f} ms ({100*tot["exec"]/acc:.0f}%)  '
          f'flush {tot["flush"]/1e3:.1f} ms ({100*tot["flush"]/acc:.0f}%)  '
          f'barrier {tot["barrier"]/1e3:.1f} ms ({100*tot["barrier"]/acc:.0f}%)  '
          f'imbalance {tot["imb"]/1e3:.1f} ms ({100*tot["imb"]/acc:.0f}%)  '
          f'[per-op barrier {1e3*tot["barrier"]/n_ops/1e3:.1f} us]  solo-op wall {tot["solo"]/1e3:.2f} ms')
    if g1:
        print(f'  ideal (1c/{N}) {T1/N/1e3:.1f} ms; lost {Tn/1e3 - T1/N/1e3:.1f} ms')
    hdr = f'  {"class":42s} {"n":>3s} {"1c ms":>7s} {N}c ms  {"x":>5s} {"exec":>6s} {"max/mean":>8s} {"flush":>6s} {"barr":>6s} {"imb":>6s} {"loss ms":>7s} solo'
    print(hdr)
    rows = []
    for k, a in agg.items():
        wall = a['exec'] + a['flush'] + a['barrier'] + a['imb']
        one = c1.get(k, 0.0)
        loss = wall - one / N
        rows.append((loss, k, a, wall, one))
    for loss, k, a, wall, one in sorted(rows, key=lambda r: -r[0])[:top]:
        mm = a['exec_max'] / a['exec'] if a['exec'] else 0
        sp = one / wall if wall else 0
        print(f'  {k[:42]:42s} {int(a["n"]):3d} {one/1e3:7.2f} {wall/1e3:6.2f}  {sp:5.2f} {a["exec"]/1e3:6.2f} {mm:8.2f} '
              f'{a["flush"]/1e3:6.2f} {a["barrier"]/1e3:6.2f} {a["imb"]/1e3:6.2f} {loss/1e3:7.2f} {int(a["solo"]) or ""}')

def is_prefill(b):
    for o in b['ops']:
        if o['op'].startswith('MUL_MAT') and '_ID' not in o['op']:
            for t in o['dims'].split(' -> ')[-1].split(' x '):
                d = t.split(':')
                if len(d) > 1 and int(d[1]) > 1:
                    return True
    return False

def decode_tokens(sess):
    """-> names, [token]; token = [batch index] of the decode batches up to result_output."""
    names = sorted(sess, key=lambda s: (s != 'HTP0', s))
    nb = min(len(sess[s]) for s in names)
    b0 = sess[names[0]]
    toks, cur = [], []
    for i in range(nb):
        if is_prefill(b0[i]):
            cur = []
            continue
        cur.append(i)
        if any(o['dst'].startswith('result_output') for o in b0[i]['ops']):
            toks.append(cur); cur = []
    return names, toks

def token_ops(sess, names, tok):
    return [[o for i in tok for o in op_components(sess[s][i])] for s in names]

def decode(paths, top):
    ref = None
    for p in paths:
        sess = parse(p)
        names, toks = decode_tokens(sess)
        N = len(names)
        print(f'== {p}: {N} session(s), {len(toks)} decode tokens')
        if len(toks) < 3:
            print('  too few decode tokens'); continue
        b0 = sess[names[0]]
        rows = []
        for k, t in enumerate(toks):
            dsp = sum(max(sess[s][i]['usec'] for s in names) for i in t)
            nops = sum(len(b0[i]['ops']) for i in t)
            per = None
            if k + 1 < len(toks) and toks[k + 1][0] == t[-1] + 1 and b0[t[0]]['mhz']:
                per = (b0[toks[k + 1][0]]['start64'] - b0[t[0]]['start64']) / b0[t[0]]['mhz']
            rows.append((dsp, per, len(t), nops, k))
        rows = rows[2:]  # skip warmup / first tokens
        dsp_med = st.median(r[0] for r in rows)
        pers = [r[1] for r in rows if r[1]]
        per_med = st.median(pers) if pers else 0
        print(f'  per token (median of {len(rows)}): DSP {dsp_med/1e3:.2f} ms  period {per_med/1e3:.2f} ms  '
              f'gap {(per_med - dsp_med)/1e3:.2f} ms  batches {st.median(r[2] for r in rows):.0f}  ops {st.median(r[3] for r in rows):.0f}'
              + (f'  -> {1e6/per_med:.1f} t/s (profiled)' if per_med else ''))
        mid = sorted(rows, key=lambda r: r[0])[len(rows) // 2][4]
        gn = token_ops(sess, names, toks[mid])
        if N == 1 and ref is None:
            ref = gn[0]
        report(ref if N > 1 else None, gn, top)

if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    top = 25
    if '--top' in sys.argv:
        top = int(sys.argv[sys.argv.index('--top') + 1]); args.remove(str(top))
    sel = None
    if '--select' in sys.argv:
        sel = sys.argv[sys.argv.index('--select') + 1]; args.remove(sel)
    if sel == 'decode':
        decode(args, top)
    else:
        analyze(args[0], args[1], top)
