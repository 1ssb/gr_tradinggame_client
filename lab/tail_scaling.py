import numpy as np, sys
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__file__), '..', 'rounds', 'round2')); from solution import AdaptiveStopping
T,L,G=2000,15,20000
def run(law,ref):
    p=AdaptiveStopping(warmup=0); p.sorted_rewards=sorted(ref.tolist())
    # theta[n] for n=1..T computed once (same recursion, true law)
    import bisect
    th=np.array([0.0]+[p.threshold(n,L) for n in range(1,T+1)])
    R=law(np.random.default_rng(7),(G,T))
    for c in [0.8,0.9,1.0,1.1,1.2,1.35]:
        s=np.zeros(G); lu=np.zeros(G)
        for t in range(1,T+1):
            x=R[:,t-1]; acc=(t>lu)&(x>np.maximum(c*th[T-t+1],0)) & (x>0)
            s+=np.where(acc,x,0); lu=np.where(acc,t+L,lu)
        q=np.quantile(s,[0.5,0.99,0.999]); print(f'  c={c:4} mean={s.mean():8.2f} sd={s.std():6.2f} q50={q[0]:8.2f} q99={q[1]:8.2f} q999={q[2]:8.2f} max={s.max():8.2f}',flush=True)
for name,law in [('normal',lambda r,sh:r.normal(0,1,sh)),('exp10',lambda r,sh:r.exponential(10,sh))]:
    print(name); run(law,law(np.random.default_rng(1),200000))
