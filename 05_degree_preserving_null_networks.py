"""Degree-sequence control: python 05_degree_preserving_null_networks.py [--test]."""
from pathlib import Path
import argparse, hashlib, itertools, json, time
import numpy as np
import pandas as pd
from numba import njit, prange, set_num_threads, get_num_threads

from config import S as BASE, CODE, ARCHIVE
config = json.loads((CODE/'settings.json').read_text())
SEED = config['seed']
DRAWS = config['null_draws']
assert DRAWS == 500 and SEED == 181226
M = ('clustering', 'efficiency')


@njit(cache=True, inline='always')
def count(x):
    n = 0
    while x:
        x &= x - np.uint64(1)
        n += 1
    return n


@njit(cache=True)
def metrics(a, n):
    # Two words per adjacency row, the second used for nodes 64–99.
    low = np.zeros(n, np.uint64)
    high = np.zeros(n, np.uint64)
    degree = np.zeros(n, np.int64)
    code = np.uint64(1469598103934665603)
    for i in range(n):
        for j in range(n):
            if a[i,j]:
                degree[i] += 1
                if j < 64:
                    low[i] |= np.uint64(1) << np.uint64(j)
                else:
                    high[i] |= np.uint64(1) << np.uint64(j-64)
        code = ((code ^ low[i]) * np.uint64(1099511628211) ^ high[i]) * np.uint64(1099511628211)
    c, e = 0., 0.
    for i in range(n):
        d = degree[i]
        if d == 0:
            continue
        x, y = low[i], high[i]
        l, h = np.uint64(0), np.uint64(0)
        tri = 0
        for j in range(n):
            if a[i,j]:
                l |= low[j]
                h |= high[j]
                tri += count(x & low[j]) + count(y & high[j])
        if d > 1:
            c += tri / (d * (d-1))
        if i < 64:
            x |= np.uint64(1) << np.uint64(i)
        else:
            y |= np.uint64(1) << np.uint64(i-64)
        f, g = l & ~x, h & ~y
        e += d
        dist = 2
        while f or g:
            e += (count(f) + count(g)) / dist
            x |= f
            y |= g
            if count(x) + count(y) == n:
                break
            l, h = np.uint64(0), np.uint64(0)
            for j in range(n):
                if j < 64:
                    include = f & (np.uint64(1) << np.uint64(j))
                else:
                    include = g & (np.uint64(1) << np.uint64(j-64))
                if include:
                    l |= low[j]
                    h |= high[j]
            f, g = l & ~x, h & ~y
            dist += 1
    return c/n, e/(n*(n-1)), code, degree


@njit(cache=True)
def sample(original, n, seed, steps, draws):
    c, e, _, degree = metrics(original, n)
    u, v = np.where(np.triu(original[:n,:n], 1))
    m = len(u)
    values = np.empty((draws,3))
    hashes = np.empty(draws, np.uint64)
    accepted = 0
    proposals = 0
    for chain in range(4):
        np.random.seed(seed + chain)
        a = original.copy()
        left, right = u.copy(), v.copy()
        for draw in range(draws//4):
            idx = chain*(draws//4) + draw
            k = (20 if draw == 0 else 0)*m + steps*m
            proposals += k
            for _ in range(k):
                if m < 2:
                    continue
                i,j = np.random.randint(m),np.random.randint(m)
                if i == j:
                    continue
                p,q = left[i],right[i]
                r,s = left[j],right[j]
                if p == r or p == s or q == r or q == s:
                    continue
                if np.random.randint(2):
                    r,s = s,r
                if a[p,r] or a[q,s]:
                    continue
                a[p,q] = a[q,p] = a[r,s] = a[s,r] = False
                a[p,r] = a[r,p] = a[q,s] = a[s,q] = True
                left[i],right[i],left[j],right[j] = p,r,q,s
                accepted += 1
            ck, ek, hashes[idx], dk = metrics(a,n)
            overlap = 0
            for i in range(n):
                if dk[i] != degree[i] or a[i,i]:
                    raise ValueError("degree/self-loop")
                for j in range(i):
                    if a[i,j] != a[j,i]:
                        raise ValueError("asymmetry")
                    overlap += a[i,j] and original[i,j]
            values[idx,0],values[idx,1],values[idx,2] = ck,ek,overlap
    return values, hashes, accepted, proposals, c, e


@njit(cache=True,parallel=True)
def batch(adjs, ns, seeds):
    b = len(ns)
    v = np.empty((b,DRAWS,3))
    h = np.empty((b,DRAWS),np.uint64)
    info = np.empty((b,4))
    for i in prange(b):
        vv, hh, acc, prop, c, e = sample(adjs[i], ns[i], seeds[i], 5, DRAWS)
        v[i],h[i] = vv,hh
        info[i,0],info[i,1],info[i,2],info[i,3] = acc,prop,c,e
    return v,h,info



def exact(a):
    degree = a.sum(0).astype(int)
    if np.count_nonzero(degree) > 24:
        return None
    b = np.zeros_like(a)
    vals = []
    calls = 0

    def visit(d):
        nonlocal calls
        calls += 1
        if calls > 6000 or len(vals) > 1000:
            raise OverflowError
        i = d.argmax()
        if d[i] == 0:
            c,e,_,k = metrics(b,len(b))
            assert np.array_equal(k,degree)
            vals.append([c,e,np.count_nonzero(a & b)//2])
            return
        others = np.flatnonzero(d)
        others = others[others != i]
        for js in itertools.combinations(others,d[i]):
            rest = d.copy()
            rest[i] = 0
            for j in js:
                rest[j] -= 1
                b[i,j] = b[j,i] = True
            visit(rest)
            for j in js:
                b[i,j] = b[j,i] = False
    try:
        visit(degree)
    except OverflowError:
        return None
    return np.array(vals)


def diagnostics(vals):
    if np.ptp(vals) < 1e-12:
        return np.nan,np.nan
    a = vals.reshape(4,-1)
    w = a.var(1,ddof=1).mean()
    rh = np.sqrt(1-1/a.shape[1]+a.mean(1).var(ddof=1)/w) if w else np.inf
    ac = np.corrcoef(a[:,:-1].ravel(), a[:,1:].ravel())[0,1]
    return rh,ac


def summarize(i,a,seed,vals,hashes,info):
    acc, prop, c, e = info
    enum = exact(a) if len(set(hashes)) < 490 or len(a) <= 9 else None
    is_exact = enum is not None
    row = dict(graph_id=i,seed=seed,proposals=int(prop),accepted=int(acc),
               rate=acc/max(prop,1),sampled_distinct=len(set(hashes)),
               method='exact' if is_exact else 'switch',samples=len(enum) if is_exact else DRAWS)
    if is_exact:
        vals = enum
    flags = []
    for j,name in enumerate((*M,'overlap')):
        v = vals[:,j]
        rh,ac = (np.nan,np.nan) if is_exact else diagnostics(v)
        row[name+'_rhat'],row[name+'_lag1'] = rh,ac
        if not is_exact and (rh>1.1 or abs(ac)>.3 or not acc or len(set(hashes))<2):
            flags.append(name)
    row['mixing_ok'] = not flags
    row['mixing_flags'] = ','.join(flags)
    for j,name in enumerate(M):
        v = vals[:,j]
        sd = v.std(ddof=0 if is_exact else 1) if np.ptp(v)>1e-12 else 0.
        obs = [c,e][j]
        delta = obs-v.mean()
        row.update({name:obs,name+'_mean':v.mean(),name+'_sd':sd,
                    name+'_delta':delta if not flags else np.nan,
                    name+'_z':delta/sd if sd and not flags else np.nan,
                    name+'_constant':sd==0})
    return row


def test_null():
    import networkx as nx
    for g in (nx.gnp_random_graph(6,.20,seed=123),nx.gnp_random_graph(14,.20,seed=123),
              nx.gnp_random_graph(100,.20,seed=123), nx.path_graph(100),
              nx.disjoint_union(nx.path_graph(5),nx.empty_graph(3))):
        n = len(g)
        a = nx.to_numpy_array(g,dtype=bool)
        v,h,info = batch(a[None],np.array([n]),np.array([123]))
        assert np.allclose(info[0,2:],[nx.average_clustering(g),nx.global_efficiency(g)])
        assert np.array_equal(sample(a,n,123,5,DRAWS)[0],v[0])
    b = nx.to_numpy_array(nx.cycle_graph(6),dtype=bool)
    enum = exact(b)
    assert len(enum)==70 and np.isclose(enum[:,0].mean(),1/7)
    v,h,_,_,_,_ = sample(b,6,123,5,10000)
    assert len(set(h))==70 and np.allclose(v[:,:2].mean(0),enum[:,:2].mean(0),atol=.02)
    print('Null graph tests passed',flush=True)


def main():
    t = time.monotonic()
    f = BASE/'graphs.npz'
    ck = BASE/'null_checkpoints'
    ck.mkdir(exist_ok=True)
    z = np.load(f)
    a = np.ascontiguousarray(z['adj'],dtype=bool)
    n = z['n'].astype(np.int64)
    meta = pd.read_csv(BASE/'graphs.csv')
    assert np.array_equal(meta.graph_id,np.arange(len(a)))
    keys = np.arange(len(a))
    seeds = SEED + 4*keys
    key = hashlib.sha256(a.tobytes()+n.tobytes()+Path(__file__).read_bytes()).hexdigest()[:16]
    pieces = []
    for start in range(0,len(a),112):
        ids = keys[start:start+112]
        path = ck/f'{key}_{start:05d}.csv'
        if not path.exists():
            v,h,info = batch(a[ids],n[ids],seeds[ids])
            rows = [summarize(i,a[i,:n[i],:n[i]],seeds[i],v[k],h[k],info[k]) for k,i in enumerate(ids)]
            block = pd.DataFrame(rows)
            tmp = path.with_suffix('.tmp')
            block.to_csv(tmp,index=False)
            tmp.replace(path)
        pieces.append(pd.read_csv(path))
        print(ids[-1]+1,'of',len(a),round(time.monotonic()-t,1),'seconds',flush=True)
    df = pd.concat(pieces,ignore_index=True)
    for metric in M:
        assert np.allclose(df[metric],meta[metric],atol=1e-10,rtol=0)
    df.to_csv(BASE/'null_subjects.csv',index=False)
    print(df.method.value_counts(),df[['mixing_ok','clustering_constant','efficiency_constant']].sum())


if __name__=='__main__':
    set_num_threads(min(12,get_num_threads()))
    parser = argparse.ArgumentParser()
    parser.add_argument('--test',action='store_true')
    parser.add_argument('--reuse',action='store_true')
    args = parser.parse_args()
    if args.reuse:
        import shutil
        old = ARCHIVE/'04_Sensitivity_analyses'
        settings = json.loads((old/'config.json').read_text())
        assert all(settings[k]==config[k] for k in ['seed','densities','null_draws'])
        with np.load(old/'graphs.npz') as a, np.load(BASE/'graphs.npz') as b:
            for key in ['n','adj']:
                np.testing.assert_array_equal(a[key],b[key])
        pd.testing.assert_frame_equal(pd.read_csv(old/'graphs.csv'),pd.read_csv(BASE/'graphs.csv'))
        shutil.copyfile(old/'null_subjects.csv',BASE/'null_subjects.csv')
    elif args.test:
        test_null()
    else:
        main()
