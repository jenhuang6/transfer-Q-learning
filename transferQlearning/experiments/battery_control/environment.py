"""CityLearn's actual Battery/PV device models with the official hourly net-import bill."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parents[1]/'data/raw/citylearn'))
from citylearn.energy_model import Battery,PV
from citylearn.base import EpisodeTracker
FOLDER=ROOT.parents[1]/'data/raw/citylearn/data/datasets/citylearn_challenge_2022_phase_all'
H=24;A=3;region_index=1
def read_building(number):
    schema=json.loads((FOLDER/'schema.json').read_text());cfg=schema['buildings'][f'Building_{number}']
    et=EpisodeTracker(0,23);et.next_episode(24,False,False,0)
    args=dict(seconds_per_time_step=3600,random_seed=1729,episode_tracker=et)
    storage=Battery(**cfg['electrical_storage']['attributes'],initial_soc=0.,**args)
    pv=PV(**cfg['pv']['attributes'],**args)
    d=pd.read_csv(FOLDER/cfg['energy_simulation']);p=pd.read_csv(FOLDER/cfg['pricing'])
    assert (d[['cooling_demand','heating_demand','dhw_demand']]==0).all().all()
    load=d.non_shiftable_load.to_numpy();solar=pv.get_generation(d.solar_generation.to_numpy())
    clock=(d.hour.to_numpy()%24)*2*np.pi/24
    day=(d.day_type.to_numpy()-1)*2*np.pi/7
    features=np.column_stack([(load-solar)/5,load/5,solar/5,p.electricity_pricing,
        np.sin(clock),np.cos(clock),np.sin(day),np.cos(day)]).reshape(-1,24,8)
    assert np.isfinite(features).all()
    return storage,features
def rollout(storage,features,day,policy):
    storage.reset();xx=[];act=[];reward=[];physical=[]
    for h,row in enumerate(features[day]):
        x=np.r_[storage.soc[h],row].astype('f');a=int(policy(h,x));storage.charge((a-1)*storage.nominal_power)
        grid=row[0]*5+float(storage.energy_balance[h]);cost=max(0.,grid)*row[3]
        xx.append(x);act.append(a);reward.append(-cost);physical.append(cost)
        if h<23:storage.next_time_step()
    # Empty initial battery and zero salvage. Discard leftover energy at daily boundary.
    return np.stack(xx),np.array(act),np.array(reward),sum(physical)
def collect():
    folder=ROOT/'datasets/city_cache';folder.mkdir(exist_ok=True)
    for b in range(1,18):
        path=folder/f'{b}.npz'
        if path.exists():continue
        storage,feat=read_building(b);rows=[];days=[]
        for day in range(240):
            for rep in range(4):
                rng=np.random.default_rng([10601,b,day,rep])
                def policy(h,x):
                    if rep<3 or rng.random()<.25:return rng.integers(3)
                    return 2 if x[1]<0 else (0 if x[4]>.30 else 1)
                rows.append(rollout(storage,feat,day,policy)[:3]);days.append(day)
        x,a,r=map(np.stack,zip(*rows));np.savez_compressed(path,x=x,a=a,r=r,day=days,block=np.array(days)//7,
            done=np.broadcast_to(np.arange(24)==23,a.shape))
        print('city offline',b,flush=True)
if __name__=='__main__':collect()
