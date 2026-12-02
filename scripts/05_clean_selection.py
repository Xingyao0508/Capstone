"""Clean train / validation / test evaluation of the segment-model design.

No choice is made with CP07. Candidates (110): no segmentation, every single variable
and every pair from 10 pre-decision variables, each with FREE_SHIP-only or all actions.
  Standard: train on campaigns before CP06, select on CP06 only.
  Middle:   forward validation on CP04, CP05, CP06 (each trained on earlier campaigns), select on the average.
The selected design is refit on CP01-CP06 and scored ONCE on CP07.
Output: outputs/clean_selection_validation.csv, clean_selection_cp07_test.csv
"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import warnings; warnings.filterwarnings('ignore')
import itertools, numpy as np, pandas as pd
from uplift.data import feature_lists, load_exploration
from uplift.models.segment import SegmentUplift, ConstantATE
from uplift.allocation import SegmentCost, allocate
from uplift.evaluation import dr_scores, nuisance_outcomes, one_hot, cluster_bootstrap
from uplift import baselines as B
num,cat=feature_lists(); e=load_exploration()
e['tenure_band']=pd.cut(e.customer_tenure_days,[-1,365,730,1e9],labels=['<1y','1-2y','2y+']).astype(str)
e['has_order']=(e.prior_order_count>0).astype(int)
e['web_90d']=(e.days_since_last_session.notna()&(e.days_since_last_session<=90)).astype(int)
for c in ['region','acquisition_channel','preferred_category']: e[c]=e[c].fillna('Missing')
CANDS=['is_member','zone_group','shipping_zone','customer_tier','tenure_band','has_order','web_90d','region','acquisition_channel','preferred_category']
SEGS=[[]]+[[c] for c in CANDS]+[list(p) for p in itertools.combinations(CANDS,2) if not {'zone_group','shipping_zone'}<=set(p)]
SPECS=[(tuple(s),acts) for s in SEGS for acts in ['FS_only','all']]
def label(spec):
    s,a=spec; return (' x '.join(s) if s else 'no segmentation')+f' [{a}]'
def policy(spec,tr,te):
    segs,acts=spec; allowed=(3,) if acts=='FS_only' else (1,2,3)
    m=(SegmentUplift(segments=list(segs),allowed_actions=allowed) if segs else ConstantATE(allowed_actions=allowed)).fit(tr,tr.t.to_numpy(),tr.ncm_14d.to_numpy())
    cost=SegmentCost().fit(tr,tr.t.to_numpy(),tr.promo_cost_14d.to_numpy()).predict(te)
    return allocate(m.predict_effects(te),cost,n_reference=2776)
cache={}
def val_score(spec,vc):
    tr=e[e.campaign_id<vc].reset_index(drop=True); te=e[e.campaign_id==vc].reset_index(drop=True)
    if vc not in cache: cache[vc]=(tr,te,nuisance_outcomes(tr,te,num,cat))
    tr,te,mu=cache[vc]
    return dr_scores(one_hot(policy(spec,tr,te)),te.ncm_14d.to_numpy(),te.t.to_numpy(),mu).mean()
V={vc:{spec:val_score(spec,vc) for spec in SPECS} for vc in ['CP04','CP05','CP06']}
std_pick=max(SPECS,key=lambda s:V['CP06'][s])
mid_scores={s:np.mean([V[v][s] for v in V]) for s in SPECS}; mid_pick=max(SPECS,key=mid_scores.get)
print('Standard (select on CP06 only)  ->',label(std_pick),f'| CP06 val {V["CP06"][std_pick]:.2f}')
print('Middle (select on CP04-06 avg)  ->',label(mid_pick),f'| avg val {mid_scores[mid_pick]:.2f}')
print('\nTop 5 by middle criterion:'); 
for s in sorted(SPECS,key=lambda s:-mid_scores[s])[:5]: print(f'  {label(s):45s} avg {mid_scores[s]:6.2f} | CP04 {V["CP04"][s]:6.2f} CP05 {V["CP05"][s]:6.2f} CP06 {V["CP06"][s]:6.2f}')
mx=(('is_member','zone_group'),'FS_only'); print(f'  (member x zone [FS_only] rank by middle: {sorted(SPECS,key=lambda s:-mid_scores[s]).index(mx)+1}/{len(SPECS)}, avg {mid_scores[mx]:.2f})')
# ---- test once on CP07 (train CP01-06)
tr=e[e.campaign_id<'CP07'].reset_index(drop=True); te=e[e.campaign_id=='CP07'].reset_index(drop=True)
mu=nuisance_outcomes(tr,te,num,cat); y,t=te.ncm_14d.to_numpy(),te.t.to_numpy()
S={'Standard pick: '+label(std_pick):dr_scores(one_hot(policy(std_pick,tr,te)),y,t,mu),
   'Middle pick: '+label(mid_pick):dr_scores(one_hot(policy(mid_pick,tr,te)),y,t,mu),
   'Random 60% FREE_SHIP':dr_scores(B.random_free_ship(len(te)),y,t,mu),
   'ALL_NO_OFFER':dr_scores(B.all_no_offer(len(te)),y,t,mu)}
res=cluster_bootstrap(S,te.customer_id.to_numpy(),'Random 60% FREE_SHIP')
pd.set_option('display.width',250); print('\nCP07 test (scored once):'); print(res.round(2).to_string(index=False))
from uplift.config import OUTPUT_DIR
pd.DataFrame([dict(spec=label(sp),CP04=V['CP04'][sp],CP05=V['CP05'][sp],CP06=V['CP06'][sp],avg=mid_scores[sp]) for sp in SPECS]).sort_values('avg',ascending=False).to_csv(OUTPUT_DIR/'clean_selection_validation.csv',index=False)
res.to_csv(OUTPUT_DIR/'clean_selection_cp07_test.csv',index=False)
