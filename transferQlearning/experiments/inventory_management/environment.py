"""M5 demand-path inventory simulator. Decisions precede sales and new orders arrive next day."""
import sys,json,hashlib
import pandas as pd,numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
F=ROOT.parents[1]/'data/raw/m5';CACHE=ROOT/'datasets/m5_cache';CAL=ROOT/'datasets/inventory_paths.npz'
TRAIN=range(180);VAL=range(180,208);TEST=range(208,240)
START=196 # first order day d_197; historical prices/demand are available in the lookback
def prepare():
    if CAL.exists():return
    calendar=pd.read_csv(F/'calendar.csv');sales=pd.read_csv(F/'sales_train_evaluation.csv');prices=pd.read_csv(F/'sell_prices.csv')
    days=[f'd_{i}' for i in range(1,START+240*7+1)]
    s=sales[sales.dept_id=='FOODS_3'];stores=sorted(s.store_id.unique());trainend=START+180*7
    selected_prices=prices[prices.item_id.isin(s.item_id.unique())]
    piv=selected_prices.pivot(index=['store_id','item_id'],columns='wm_yr_wk',values='sell_price')
    weeks=calendar.wm_yr_wk.to_numpy()[:len(days)]
    valid_train=np.unique(weeks[START-28:trainend])
    eligible=piv.reindex(columns=valid_train).notna().all(axis=1);common=set.intersection(*(set(eligible.loc[st].index[eligible.loc[st]]) for st in stores))
    ss=s[s.item_id.isin(common)].set_index(['store_id','item_id'])
    vol=ss.loc['CA_1',days[START:trainend]].mean(axis=1).sort_values()
    vol=vol[vol>0];assert len(vol)>=8
    items=vol.index[np.linspace(0.1,0.9,8).__mul__(len(vol)-1).astype(int)].tolist()
    idx=pd.MultiIndex.from_product([stores,items],names=['store_id','item_id'])
    demand=ss.reindex(idx)[days].to_numpy(dtype=float).reshape(len(stores),len(items),-1)
    pp=piv.reindex(index=idx,columns=weeks).to_numpy().reshape(demand.shape)
    # Trajectories without contemporaneous posted prices are ineligible; never fill from future prices.
    dates=pd.to_datetime(calendar.date.iloc[:len(days)])
    np.savez_compressed(CAL,stores=stores,items=items,demand=demand,price=pp,wday=dates.dt.weekday.to_numpy(),dates=np.asarray(dates.dt.strftime('%Y-%m-%d'),dtype='U10'))
def scenario(z,store,w,i,policy):
    start=START+7*w;d=z['demand'][store,i];p=z['price'][store,i];wday=z['wday']
    if not np.isfinite(p[start:start+7]).all():return None
    stock=round(2*d[start-28:start].mean());initial=stock;due=0;xx=[];aa=[];rr=[]
    for h in range(7):
        j=start+h;mu=d[j-28:j].mean();scale=max(mu,.5);day=wday[j]
        x=np.array([stock/10,(stock+due)/scale, due/10,d[j-1]/10,mu/10,p[j]/5,
                  np.sin(2*np.pi*day/7),np.cos(2*np.pi*day/7)],dtype='f')
        a=int(policy(h,x));qty=int(np.ceil([0,2,5][a]*scale));stock+=due
        sold=min(stock,d[j]);lost=d[j]-sold;stock-=sold
        profit=p[j]*(sold-.75*qty-.01*stock-.25*lost)-.25*(qty>0)
        if h==0:profit-=.75*p[j]*initial
        due=qty;xx.append(x);aa.append(a);rr.append(profit)
    return np.stack(xx),np.array(aa),np.array(rr)
def collect():
    prepare();CACHE.mkdir(exist_ok=True)
    with np.load(CAL) as f:z=dict(f)
    for st,s in enumerate(z['stores']):
        p=CACHE/f'{s}.npz'
        if p.exists():continue
        rows=[];blocks=[];ups=[]
        for w in TRAIN:
            for i in range(len(z['items'])):
                rng=np.random.default_rng([10603,st,w,i])
                def policy(h,x):return rng.integers(3) if rng.random()<.85 else (1 if x[1]<2 else 0)
                v=scenario(z,st,w,i,policy);assert v is not None
                rows.append(v);blocks.append(w);ups.append(i)
        x,a,r=map(np.stack,zip(*rows));np.savez_compressed(p,x=x,a=a,r=r/10,day=blocks,block=blocks,upc=ups,done=np.broadcast_to(np.arange(7)==6,a.shape))
def evaluate(target,pp):
    import learner as m
    with np.load(CAL) as f:z=dict(f)
    st=list(z['stores']).index(target);rows=[]
    for w in TEST:
        for i in range(len(z['items'])):
            def policy(h,x):return np.argmax(m.predict(pp,np.r_[x,np.eye(7,dtype='f')[h]].astype('f')))
            v=scenario(z,st,w,i,policy)
            if v is None:continue
            rr=v[2];rows.append(dict(scenario=f'{w}:{z["items"][i]}',cluster=w,product=str(z['items'][i]),return_value=float(rr@(.95**np.arange(7))),physical=float(rr.sum())))
    return rows
if __name__=='__main__':collect()
