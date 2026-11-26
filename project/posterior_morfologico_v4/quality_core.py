"""Diagnostica esplorativa delle epoche. Solo NumPy; nessun simulatore."""
from collections import Counter
import numpy as np
import legacy_core as old

SETTINGS = {
    "version": "quality_pilot_1",
    "window_s": [5.1, 200.0], "epoch_s": [-1, 3],
    "baseline_s": [-1, -.5], "sigma": "1.4826 * MAD del rate nella baseline; fluttuazioni locali, non rumore strumentale",
    "primary": {"min_relative_amplitude": .05, "min_amplitude_over_sigma": 5},
    "sensitivity": {"relative_amplitude": [.02, .05, .1], "amplitude_over_sigma": [2, 5, 10]},
    "interpretation": "Soglie operative esplorative, NON validate biologicamente o adattate per far vincere il riferimento. Rilevatore originale invariato: il QC valuta solo i picchi che esso ha rilevato.",
    "normalization": "(rate-baseline)/(peak-baseline), solo per eventi che superano il QC; nessun clipping del profilo o del denominatore",
    "classification": "Etichette descrittive sovrapponibili, non classi biologiche: plateau se occupancy80 nel primo secondo >=0.5; mancato ritorno se mediana normalizzata a 2.5-3 s >0.1. Nessuna di queste etichette elimina un evento.",
    "ranking": "Distanze descrittive sullo stesso riferimento, nessuna nuova graduatoria convalidata. Epoche QC >=3 per confronto di profili; CV=0 non impedisce il QC morfologico. Nuova analisi esplorativa anche sui semi prima usati per verifica.",
}


def flags(amplitude, peak, sigma, relative=.05, snr=5):
    if not np.isfinite([amplitude, peak, sigma]).all() or peak <= 0 or sigma < 0:
        return ["invalid_peak_or_baseline"]
    floor = 32*np.finfo(float).eps*max(1., abs(peak))
    if amplitude <= floor:
        return ["nonpositive_or_numerically_tiny_amplitude"]
    reasons = []
    if amplitude/peak < relative:
        reasons.append("small_excursion_relative_to_peak")
    if amplitude < snr*sigma:
        reasons.append("small_excursion_relative_to_local_fluctuations")
    return reasons


def epoch_metrics(epoch):
    y = np.asarray(epoch, float)
    if y.shape != old.GRID.shape or not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("Epoca non valida: richiesta griglia -1..3 s, rate finito e non negativo")
    grid = old.GRID
    baseline_values = y[(grid >= -1) & (grid <= -.5)]
    baseline = float(np.median(baseline_values))
    sigma = float(1.4826*np.median(np.abs(baseline_values-baseline)))
    peak = float(y[1000])
    amplitude = peak-baseline
    row = {"peak_rate":peak, "baseline_rate":baseline, "baseline_sigma_mad":sigma,
           "amplitude_above_baseline":amplitude,
           "relative_amplitude":amplitude/peak if peak>0 else None,
           "amplitude_over_sigma":amplitude/sigma if sigma>0 else None,
           "zero_baseline_mad":sigma==0,
           "qc_reasons":flags(amplitude,peak,sigma)}
    row["qc_accepted"] = not row["qc_reasons"]
    if not row["qc_accepted"]:
        return row, None
    norm = (y-baseline)/amplitude
    crossings = {f"{side}_{level}":old.crossing(grid,norm,level,side) for side in ("left","right") for level in (.1,.5,.9)}
    row.update(width_50_s=crossings['right_0.5']-crossings['left_0.5'],
               width_10_s=crossings['right_0.1']-crossings['left_0.1'],
               rise_10_90_s=crossings['left_0.9']-crossings['left_0.1'],
               decay_90_10_s=crossings['right_0.1']-crossings['right_0.9'])
    row["missing_crossing"] = not all(np.isfinite(v) for v in crossings.values())
    positive = np.maximum(norm,0)
    integrate = getattr(np,"trapezoid",None) or np.trapz
    areas = {}
    for name,lo,hi in (("area_0_1",0,1),("area_1_3",1,3),("area_0_3",0,3)):
        mask=(grid>=lo)&(grid<=hi)
        areas[name]=float(integrate(positive[mask],grid[mask]))
    row.update(areas)
    row["late_area_fraction"] = areas["area_1_3"]/areas["area_0_3"] if areas["area_0_3"]>0 else None
    row["occupancy80_first_second"] = float(np.mean(norm[(grid>=0)&(grid<1)]>=.8))
    row["time_above50_postpeak_s"] = float(np.sum(norm[(grid>=0)&(grid<3)]>=.5)*old.DT)
    row["tail_level_2p5_3"] = float(np.median(norm[(grid>=2.5)&(grid<=3)]))
    row["plateau_flag"] = row["occupancy80_first_second"]>=.5
    row["return_not_observed_flag"] = row["tail_level_2p5_3"]>.1
    return row,norm


MEASURES = ["peak_rate","baseline_rate","amplitude_above_baseline","relative_amplitude",
    "width_50_s","width_10_s","rise_10_90_s","decay_90_10_s","area_0_1","area_1_3",
    "area_0_3","late_area_fraction","occupancy80_first_second","time_above50_postpeak_s","tail_level_2p5_3"]


def analyze(rates, bursts, label):
    t,y = old.validate_rate(rates["t_ds"],rates["avgpop_rate"])
    if (y<0).any(): raise ValueError("Rate negativo")
    peaks=np.asarray(bursts.get("burst_times",[]),float)
    if peaks.ndim!=1 or not np.isfinite(peaks).all() or (np.diff(peaks)<=0).any():
        raise ValueError("Picchi non ordinati/finiti")
    rows,epochs,norms,indices=[],[],[],[]
    for peak in peaks[(peaks>=old.START)&(peaks<old.END)]:
        row={"peak_time_s":float(peak),"qc_accepted":False}
        lo,hi=peak+old.GRID[0],peak+old.GRID[-1]
        if lo<old.START or hi>=old.END or hi>t[-1]:
            row["qc_reasons"]=["incomplete_epoch"]
        elif np.any((peaks!=peak)&(peaks>=lo)&(peaks<=hi)):
            row["qc_reasons"]=["other_detected_peak_in_epoch"]
        else:
            epoch=np.interp(peak+old.GRID,t,y)
            metrics,norm=epoch_metrics(epoch)
            row.update(metrics)
            row["saved_epoch_index"]=len(epochs)
            epochs.append(epoch)
            if norm is not None:
                norms.append(norm);indices.append(len(epochs)-1)
        rows.append(row)
    accepted=[r for r in rows if r["qc_accepted"]]
    summary={"dataset":label,"peaks_common_window":len(rows),"qc_accepted_epochs":len(accepted),
             "qc_rejected_epochs":len(rows)-len(accepted),"reasons":dict(Counter(v for r in rows for v in r["qc_reasons"])),
             "state":"qc_comparable" if len(accepted)>=3 else "qc_insufficient_epochs",
             "no_detected_peaks":len(rows)==0,
             "plateau_flag_count":sum(r.get('plateau_flag',False) for r in accepted),
             "return_not_observed_count":sum(r.get('return_not_observed_flag',False) for r in accepted)}
    for name in MEASURES:
        values=[r[name] for r in accepted if r.get(name) is not None and np.isfinite(r[name])]
        summary[name+"_n"]=len(values)
        for quantile,suffix in ((25,"q25"),(50,"median"),(75,"q75")):
            summary[name+"_"+suffix]=float(np.percentile(values,quantile)) if values else None
    sensitivity=[]
    for relative in SETTINGS['sensitivity']['relative_amplitude']:
        for snr in SETTINGS['sensitivity']['amplitude_over_sigma']:
            n=sum(not flags(r['amplitude_above_baseline'],r['peak_rate'],r['baseline_sigma_mad'],relative,snr) for r in rows if 'amplitude_above_baseline' in r)
            sensitivity.append({"relative":relative,"snr":snr,"accepted_epochs":n,"comparable":n>=3})
    summary['sensitivity']=sensitivity
    profiles={}
    if norms:
        raw_accepted=np.asarray(epochs)[indices]
        for prefix,data in (("raw",raw_accepted),("normalized",np.asarray(norms))):
            for quantile,suffix in ((25,"q25"),(50,"median"),(75,"q75")):
                profiles[prefix+'_'+suffix]=np.percentile(data,quantile,axis=0)
    return summary,rows,profiles,np.asarray(epochs).reshape((-1,len(old.GRID))),np.asarray(indices,dtype=int)


def compare(summary,profiles,target_summary,target_profiles):
    if summary['state']!='qc_comparable' or target_summary['state']!='qc_comparable':return
    summary['normalized_profile_rmse']=float(np.sqrt(np.mean((profiles['normalized_median']-target_profiles['normalized_median'])**2)))
    for key in ('late_area_fraction','occupancy80_first_second','time_above50_postpeak_s','width_50_s'):
        a,z=summary.get(key+'_median'),target_summary.get(key+'_median')
        summary[key+'_difference']=a-z if a is not None and z is not None else None
