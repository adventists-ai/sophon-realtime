# 离线模拟话轮放行规则：用 check 事件（发起时静音 = sil - dt，概率 p，完成时刻 = sil）
import json,collections,sys,glob
FILES=sys.argv[1:]
eps=[]
for f in FILES:
    by=collections.defaultdict(list)
    for l in open(f):
        try: d=json.loads(l)
        except: continue
        by[d.get('sid')].append(d)
    for s,ev in by.items():
        ep=[]
        for d in ev:
            if d.get('ev')=='check':
                if ep and d['sil']<ep[-1]['sil']: eps.append((ep,'resumed')); ep=[]
                ep.append(d)
            elif d.get('ev')=='reply' and d.get('why'):
                if ep: eps.append((ep,d['why'])); ep=[]
def sim(rule, FB):
    fb=fa=rel=0; t=[]; n_res=0; n_end=0
    for ep,end in eps:
        r=None
        for c in ep:
            issue=c['sil']-c['dt']
            if c['sil']>FB+0.6: break
            if c['p']>=rule(issue) and c['sil']<=FB+0.05: r=c['sil']; break
        if end=='resumed':
            n_res+=1
            if r is not None and (ep[-1]['sil']>=r): fa+=1
        else:
            n_end+=1
            if r is None: fb+=1; t.append(FB)
            else: rel+=1; t.append(r)
    t.sort()
    return f"ends={n_end} fallback={fb/n_end:.0%} false_takeover={fa}/{n_res} rel_p50={t[len(t)//2]:.2f} p90={t[int(.9*len(t))]:.2f}"
def idx(th):   # 现行：阈值按发起时静音所在档位
    CH=[0.2,0.35,0.5,0.8,1.3,2.0]
    def f(s):
        k=max([i for i,c in enumerate(CH) if s>=c-0.02] or [0]); return th[k]
    return f
R={'T2 now (fb1.4)':(idx([0.8,0.7,0.55,0.4,0.3,0.2]),1.4),
   'T2 fb2.0':(idx([0.8,0.7,0.55,0.4,0.3,0.2]),2.0),
   'base thr fb2.0':(idx([0.7,0.6,0.5,0.35,0.25,0.15]),2.0),
   'T3 .8/.7/.55/.35/.25 fb1.4':(idx([0.8,0.7,0.55,0.35,0.25,0.2]),1.4),
   'T4 .8/.7/.5/.3/.2 fb1.4':(idx([0.8,0.7,0.5,0.3,0.2,0.15]),1.4),
   'T4 fb1.6':(idx([0.8,0.7,0.5,0.3,0.2,0.15]),1.6),
   'T5 .8/.65/.45/.3/.2 fb1.6':(idx([0.8,0.65,0.45,0.3,0.2,0.15]),1.6),
   'T6 .8/.7/.5/.35/.2 fb1.8':(idx([0.8,0.7,0.5,0.35,0.2,0.15]),1.8)}
for k,(r,fb) in R.items(): print(f"{k:28s}", sim(r,fb))
print('--- 上限：如果检查能在兜底前做完（完成时刻提前到 min(sil, FB)）')
def sim2(rule,FB,lat):
    fb=0; n=0
    for ep,end in eps:
        if end=='resumed': continue
        n+=1; ok=False
        for c in ep:
            issue=c['sil']-c['dt']
            if issue+lat<=FB and c['p']>=rule(issue): ok=True; break
        fb+= not ok
    return f"fallback={fb/n:.0%}"
for lat in (0.5,0.3,0.15):
    print('lat',lat,'T2 fb1.4',sim2(idx([0.8,0.7,0.55,0.4,0.3,0.2]),1.4,lat),' T4 fb1.4',sim2(idx([0.8,0.7,0.5,0.3,0.2,0.15]),1.4,lat))
us=collections.Counter()
for f in FILES:
    for l in open(f):
        d=json.loads(l)
        if d.get('ev')=='reply' and d.get('why')=='fallback': us['<1s' if d.get('user_sec',9)<1 else '1-2s' if d['user_sec']<2 else '2-4s' if d['user_sec']<4 else '>=4s']+=1
        elif d.get('ev')=='reply' and d.get('why')=='model': us['M<1s' if d.get('user_sec',9)<1 else 'M1-2s' if d['user_sec']<2 else 'M2-4s' if d['user_sec']<4 else 'M>=4s']+=1
print('user_sec of fallback / model releases', sorted(us.items()))
