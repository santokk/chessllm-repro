import math, random
rows=[("0",(1350,1440),61,29,10,1632,45),("1",(1450,1560),56,37,7,1753,55),("2",(1570,1720),30,69,1,1788,75)]
def perf(opp,s): return opp+400*math.log10(s/(1-s))
def skill(elo):
    e=(elo-1320)/1870; return 37.247*e**3-40.852*e**2+22.294*e-0.311
print("Formula (3)-(4) skill level at range ends:")
for r in rows: print(r[0],[round(skill(x),2) for x in r[1]])
print()
tot_s=0;tot_n=0
for sk,(lo,hi),w,l,d,paper,pm in rows:
    n=w+l+d; s=(w+0.5*d)/n
    se=math.sqrt(s*(1-s)/n)
    mid=(lo+hi)/2
    p=perf(mid,s); plo=perf(lo,s); phi=perf(hi,s)
    ci=(perf(mid,s-1.96*se),perf(mid,s+1.96*se))
    exp_at_paper=1/(1+10**((mid-paper)/400))
    print(f"skill {sk}: score {s:.3f}  perf {p:.0f} (opp range {plo:.0f}-{phi:.0f})  95%CI {ci[0]:.0f}-{ci[1]:.0f}  paper {paper}±{pm}  expected score if model were {paper}: {exp_at_paper:.2f}")
# pooled: solve rating R s.t. sum expected = sum actual
games=[]
for sk,(lo,hi),w,l,d,*_ in rows:
    mid=(lo+hi)/2; games+= [(mid,1)]*w+[(mid,0)]*l+[(mid,0.5)]*d
act=sum(g[1] for g in games)
lo_,hi_=0,4000
for _ in range(100):
    m=(lo_+hi_)/2
    e=sum(1/(1+10**((o-m)/400)) for o,_ in games)
    if e<act: lo_=m
    else: hi_=m
print(f"\npooled max-likelihood rating over 300 games: {m:.0f}")
# simulate paper's sequential update K=20 / 10, carrying rating across levels
for K in (10,20):
    finals=[]
    for t in range(2000):
        R=1500; res=[]
        for sk,(lo,hi),w,l,d,*_ in rows:
            mid=(lo+hi)/2; g=[1]*w+[0]*l+[0.5]*d; random.shuffle(g)
            for a in g: R+= K*(a-1/(1+10**((mid-R)/400)))
            res.append(R)
        finals.append(res)
    av=[sum(f[i] for f in finals)/len(finals) for i in range(3)]
    print(f"sequential update K={K}, start 1500, carried across levels: mean after each level {[round(x) for x in av]}")
