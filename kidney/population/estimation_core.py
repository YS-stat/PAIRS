"""Estimation functions of the kidney analysis (September 2026 final code): propensity-score design and fit, overlap
weights and balance, weighted Kaplan-Meier risks with influence contributions, person-cluster standard errors and the
summary of an absolute risk difference. Intervals condition on the fitted design and nuisance models."""
import db_dtypes
import numpy as np,pandas as pd
from scipy.stats import norm
from sklearn.model_selection import GroupKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegressionCV,LogisticRegression,Ridge
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor

def ess(w):
 w=np.asarray(w,float);return float(w.sum()**2/np.dot(w,w)) if np.dot(w,w)>0 else 0.
def cluster_se(d,person):
 code,ids=pd.factorize(person,sort=True);v=np.bincount(code,weights=np.asarray(d,float),minlength=len(ids));v-=v.mean()
 return float(np.sqrt(np.dot(v,v)*len(v)/max(len(v)-1,1)))
def summary(theta,d,person):
 se=cluster_se(d,person)
 return dict(effect=float(theta),se=se,lo=float(theta-1.96*se),hi=float(theta+1.96*se),p=float(2*norm.sf(abs(theta/se))) if se>0 else None)
def encode(X):
 X=pd.get_dummies(X,dummy_na=True,dtype=float).replace([np.inf,-np.inf],np.nan)
 X=X.loc[:,X.nunique(dropna=True)>1]
 imp=SimpleImputer(strategy='median',add_indicator=True);z=imp.fit_transform(X)
 names=list(imp.get_feature_names_out(X.columns));scale=StandardScaler();z=scale.fit_transform(z)
 return np.asarray(z,float),names,imp,scale
def fit_ps(X,a,person):
    # Baseline-X/treatment-only design selection. Never accepts Y or effect estimates.
    splits=list(GroupKFold(5).split(X,a,person))
    if any(len(np.unique(a[t]))<2 for t,v in splits): raise ValueError('Insufficient treatment support in person folds')
    grid=[.01,.1,1.,10.,100.]
    fit=LogisticRegressionCV(Cs=grid,cv=splits,scoring='neg_log_loss',solver='lbfgs',max_iter=5000,tol=1e-7,n_jobs=1,random_state=2026)
    fit.fit(X,a);base=float(fit.C_[0]);audit=[];fallback=None
    candidates=[base]+[v for v in grid if v>base]
    for C in candidates:
        mod=fit if C==base else LogisticRegression(C=C,solver='lbfgs',max_iter=5000,tol=1e-7,random_state=2026).fit(X,a)
        p=np.clip(mod.predict_proba(X)[:,1],1e-6,1-1e-6);w=np.where(a==1,1-p,p);dg=design(X,a,w)
        fractions=[ess(w[a==k])/max(1,np.sum(a==k)) for k in [0,1]]
        passed=dg['max_smd']<=.10 and min(fractions)>=.20 and dg['max_share']<=.02 and int(np.max(mod.n_iter_))<5000
        audit.append(dict(C=C,design=dg,min_arm_ESS_fraction=min(fractions),passed=bool(passed),iterations=int(np.max(mod.n_iter_))))
        if fallback is None:fallback=(p,w,C)
        if passed:
            fit_ps.last_audit=dict(cv_C=base,selected_C=C,candidates=audit,rule='Retain logloss-C if balance/stability pass; otherwise weaker penalty within original fixed grid; X/A only')
            return p,w,C
    fit_ps.last_audit=dict(cv_C=base,selected_C=base,candidates=audit,rule='No fixed-grid balance/stability solution; retain CV design and mark gate failure')
    return fallback
def balance(X,a,w):
 mu=[];va=[]
 for k in [0,1]:
  x=X[a==k];v=w[a==k];m=np.average(x,axis=0,weights=v);mu.append(m);va.append(np.average((x-m)**2,axis=0,weights=v))
 sd=np.sqrt((va[0]+va[1])/2);smd=np.divide(abs(mu[1]-mu[0]),sd,out=np.zeros_like(sd),where=sd>1e-8)
 return float(np.max(smd)),smd
def design(X,a,w):
 return dict(max_smd=balance(X,a,w)[0],ess0=ess(w[a==0]),ess1=ess(w[a==1]),max_share=max(float(w[a==k].max()/w[a==k].sum()) for k in [0,1]))
def km(time,event,a,w,tau):
 # Require risk-set support; frozen code excludes terminal hazards of1.
 for k in [0,1]:
  if np.sum(w[(a==k)&(time>=tau)])<=1e-10:raise ValueError('No arm risk-set support at horizon')
 r0,d0=km_arm(time,event,w,0,tau,a);r1,d1=km_arm(time,event,w,1,tau,a)
 return r0-r1,d0-d1,r0,r1

def censor_weights(time,event,tau):
 # Marginal reverse KM, used only for localization/sensitivity, within training fold.
 order=np.argsort(time);tt=time[order];ce=1-event[order];u,first=np.unique(tt,return_index=True)
 at=len(tt)-first;dc=np.add.reduceat(ce,first);g=np.cumprod(1-dc/at)
 def at_g(t,left=False):
  ix=np.searchsorted(u,t,side='left' if left else 'right')-1
  return np.where(ix<0,1,g[np.maximum(ix,0)])
 known=(event==1)&(time<=tau)|(time>=tau)
 y=((event==1)&(time<=tau)).astype(int);den=np.where(y==1,at_g(time,True),at_g(np.full(len(time),tau)))
 return y,np.where(known,1/np.clip(den,.05,1),0)
def crossfit_coordinate(X,a,person,time=None,event=None,tau=1095,y=None,R=None):
 pred=np.full(len(a),np.nan);fold=np.full(len(a),-1)
 for f,(tr,te) in enumerate(GroupKFold(5).split(X,a,person)):
  assert not set(person[tr])&set(person[te]);fold[te]=f
  co=tr[a[tr]==0]
  if time is not None:
   yy,ww=censor_weights(time[co],event[co],tau);ok=ww>0
   model=HistGradientBoostingClassifier(max_iter=220,learning_rate=.05,max_leaf_nodes=15,min_samples_leaf=30,l2_regularization=1.,random_state=2026+f)
   if len(np.unique(yy[ok]))<2:raise ValueError('Comparator events absent in coordinate training fold')
   model.fit(X[co][ok],yy[ok],sample_weight=ww[ok]);pred[te]=model.predict_proba(X[te])[:,1]
  else:
   co=co[R[co]];model=HistGradientBoostingRegressor(max_iter=150,learning_rate=.05,max_leaf_nodes=7,min_samples_leaf=20,l2_regularization=1.,random_state=2026+f)
   model.fit(X[co],y[co]);pred[te]=model.predict(X[te])
 assert np.isfinite(pred).all()
 z=np.log(np.clip(pred,1e-5,1-1e-5)/(1-np.clip(pred,1e-5,1-1e-5))) if time is not None else pred.copy()
 if z.std()<1e-8:raise ValueError('Degenerate localization coordinate')
 return (z-z.mean())/z.std(),pred,fold

def observation_nuisance(X,a,person,y,R):
 rho=np.full(len(a),np.nan);mu=np.full((len(a),2),np.nan)
 for f,(tr,te) in enumerate(GroupKFold(5).split(X,a,person)):
  for k in [0,1]:
   tk=tr[a[tr]==k]
   if R[tk].all():pr=np.ones(len(te))
   elif not R[tk].any():raise ValueError('No measured outcomes in arm/fold')
   else:
    clf=LogisticRegression(C=.1,max_iter=2000).fit(X[tk],R[tk]);pr=clf.predict_proba(X[te])[:,1]
   rho[te[a[te]==k]]=pr[a[te]==k]
   obs=tk[R[tk]];model=Ridge(alpha=10.).fit(X[obs],y[obs]);mu[te,k]=model.predict(X[te])
 return np.clip(rho,.05,1),mu

def continuous(y,R,a,p,L,rho,mu):
 h=L*p*(1-p);den=h.sum();out=[];ds=[]
 for k in [0,1]:
  pa=p if k==1 else 1-p
  aug=np.where((a==k)&R,(np.nan_to_num(y)-mu[:,k])/(pa*rho),0)
  val=mu[:,k]+aug;theta=np.sum(h*val)/den
  out.append(theta);ds.append(h*(val-theta)/den)
 return out[0]-out[1],ds[0]-ds[1],out[0],out[1]

def bh(p):
 p=np.asarray(p,float);o=np.argsort(p);q=np.minimum.accumulate((p[o]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1];ret=np.empty_like(q);ret[o]=np.minimum(q,1);return ret

def choose_bandwidth(X,a,w,z,minimum=200):
 grid=np.quantile(z,np.arange(.1,1,.1));audit=[]
 for h in [.15,.20,.25,.30,.40,.50,.75,1.]:
  dd=[design(X,a,w*np.exp(-.5*((z-v)/h)**2)) for v in grid]
  row=dict(h=h,min_ess=min(min(x['ess0'],x['ess1']) for x in dd),max_smd=max(x['max_smd'] for x in dd),max_share=max(x['max_share'] for x in dd))
  row['pass']=row['min_ess']>=minimum and row['max_smd']<.15 and row['max_share']<=.02;audit.append(row)
 passes=[x['h'] for x in audit if x['pass']]
 return (passes[0] if passes else None),grid,audit


# Mechanically extracted NP15; only global A/n moved into arguments.
def km_arm(time_values, event_values, full_weight, arm_code, tau, A_np):
    rows = np.flatnonzero(A_np == arm_code)
    ts = np.asarray(time_values, dtype=float)[rows]
    es = np.asarray(event_values, dtype=int)[rows]
    ws = np.asarray(full_weight, dtype=float)[rows]
    order = np.argsort(ts, kind="mergesort")
    rows, ts, es, ws = rows[order], ts[order], es[order], ws[order]
    unique_time, first = np.unique(ts, return_index=True)
    Y_all = np.cumsum(ws[::-1])[::-1][first]
    D_all = np.add.reduceat(ws * es, first)
    use = (D_all > 0) & (Y_all > D_all) & (unique_time <= tau)
    event_time, Y, D = unique_time[use], Y_all[use], D_all[use]
    row_if_sorted = np.zeros(len(rows), dtype=float)
    if len(event_time):
        denom = Y - D
        S_tau = float(np.cumprod(1.0 - D / Y)[-1])
        risk = 1.0 - S_tau
        a = D / (Y * denom)
        cum_a = np.cumsum(a)
        k_row = np.searchsorted(event_time, np.minimum(ts, tau), side="right")
        riskset = np.where(k_row > 0, cum_a[np.maximum(k_row - 1, 0)], 0.0)
        observed_event = (es == 1) & (ts <= tau)
        event_index = np.searchsorted(event_time, ts[observed_event], side="left")
        event_term = np.zeros(len(rows), dtype=float)
        event_term[observed_event] = 1.0 / denom[event_index]
        row_if_sorted = -S_tau * ws * (riskset - event_term)
    else:
        risk = 0.0
    row_if = np.zeros(len(A_np), dtype=float)
    row_if[rows] = row_if_sorted
    return risk, row_if
