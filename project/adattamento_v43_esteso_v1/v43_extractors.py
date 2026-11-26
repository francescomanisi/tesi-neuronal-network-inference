"""Original and full v43 on one native rate; no separate v42 detection."""
from copy import deepcopy
from pathlib import Path
import numpy as np
import pandas as pd
import author_measure
from compare_extract import add_height
import contratto5 as c5
import detector_v43
import feature_contract as fc
import json_safe
import mk1_backend


class V43Backend(mk1_backend.Backend):
    def __init__(self,options):
        super().__init__(options)
        self.provenance=deepcopy(self.provenance)
        self.provenance['detection'].update(detector='v4.3 complete, frozen job147844; not filter-only')

    def events(self,trains,duration):
        return detector_v43.detect(trains,duration)


def with_valid4(record,trace):
    record=add_height(record,trace)
    values=np.asarray([[record['features'].get(n,np.nan) for n in c5.FEATURES_4]],float)
    record['valid4']=bool(record['state']=='measured' and record['detected']>=3 and
                          fc.valid_mask(values,c5.FEATURES_4)[0])
    return record


def measure_all(trains,fs,duration,params,folder,options):
    folder=Path(folder)
    spikes=author_measure.real_spikes(trains,fs,duration)
    rec,original=author_measure.measure(spikes,params,folder/'originale')
    a=with_valid4(rec,original)
    rec,trace=V43Backend(options).extract(trains,fs,duration)
    rec['detection']['v43_total']=rec['detection'].pop('v42_total')
    b=with_valid4(rec,trace)
    if not np.array_equal(original['t'],trace['t']) or not np.allclose(original['rate'],trace['rate'],rtol=1e-8,atol=1e-10):
        raise ValueError('Different native rate in original/v43 comparison')
    records={'originale':a,'v43':b}
    for method,tr in [('originale',original),('v43',trace)]:
        dest=folder/method; dest.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(dest/'rate_trace.npz',**tr)
        pd.DataFrame([records[method]['features']],columns=c5.FEATURES_5).to_csv(dest/'features5.csv',index=False)
        json_safe.write_json(dest/'measurement.json',records[method])
    json_safe.write_json(folder/'measurement_context.json',{'observation':'all recorded native exc units including silent',
        'unit_count':len(trains),'same_rate_verified':True,'methods':['originale','v43'],
        'v42_executed_separately':False,'primary_feature_gate':'four temporal inputs only; height diagnostic'})
    return records
