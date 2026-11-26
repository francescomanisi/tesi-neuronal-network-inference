# -*- coding: utf-8 -*-
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from torch import Tensor
from time import time

# --- 1. Import dei moduli automind ---
from automind.sim import b2_interface, runners
from automind.inference import inferer
from automind.utils import data_utils, analysis_utils, dist_utils, plot_utils

# --- CONFIGURAZIONE PERCORSI ---
BASE_PATH = "/scratch1/fmanisi/automind_sara_test/"
DATA_DIRS = os.path.join(BASE_PATH, "demo2_data/")
OUT_DIR = DATA_DIRS

print("[INFO] Caricamento dati da: " + str(DATA_DIRS))

# --- 2. CARICAMENTO MODELLO ---
path_dict = data_utils.extract_data_files(
    DATA_DIRS,
    [
        "posterior.pickle",
        "params_dict_analysis_updated.pickle",
        "summary_data_merged.csv",
    ],
)

_, posterior, params_dict = data_utils.load_df_posteriors(path_dict)

print("\n--- INFORMAZIONI POSTERIOR ---")
print(posterior)

cols_features = list(posterior.x_bounds_and_transforms.keys())
print("-------------------------")
print("Density estimator was trained on these features: " + str(cols_features))

# --- 3. CARICAMENTO E PROCESSAMENTO DATI TARGET (REALI) ---
# Il file example_raw_data.npz si trova ora in demo2_data/
raw_data_path = os.path.join(BASE_PATH, "input_corrente_automind.npz")

print("\n[INFO] Caricamento dato reale da: " + str(raw_data_path))
new_data = np.load(raw_data_path, allow_pickle=True)

# Estrazione variabili dal file .npz
spikes_in_list = new_data['spikes']
t_end = new_data['t_end']
rec_name = new_data['recording_name']
fs = new_data['fs']

print("[OK] Registrazione " + str(rec_name) + " caricata!")
print("[INFO] Durata: " + str(t_end) + " secondi | Frequenza: " + str(fs) + " Hz")

# Conversione della lista di spike in formato dizionario
print("[INFO] Conversione spike trains in formato dizionario...")
spikes_dict = data_utils.convert_spike_array_to_dict(spikes_in_list, fs, 'exc_spikes')
spikes_dict['t_end'] = t_end

# Analisi dei burst del dato reale
print("[INFO] Calcolo delle feature dei burst (dato reale)...")
spikes_analyzed = analysis_utils.compute_spike_burst_features(spikes_dict, params_dict)

print("[OK] Analisi dato reale completata!")

# --- 4. VISUALIZZAZIONE DATO REALE (TARGET) ---
print("\n[INFO] Generazione del grafico del dato reale...")

xlims = [0, 250] 
fig, axs = plt.subplots(2, 1, figsize=(10, 6))

# Raster Plot
plot_utils._plot_raster_pretty(
    spikes_dict, 
    plot_inh=False, 
    XL=xlims, 
    every_other=50, 
    fontsize=8, 
    ax=axs[0]
)
axs[0].set_title("Raster Plot - Dato Reale (Organoide)", fontsize=10)

# Firing Rate Plot
plot_utils._plot_rates_pretty(
    spikes_analyzed[1],
    XL=xlims,        
    pops_to_plot=["avgpop_rate"],
    fontsize=8,
    ax=axs[1],
    color="k"        
)
axs[1].set_ylabel("Rate", labelpad=-5)

# Linee rosse per i burst
burst_times = spikes_analyzed[2]['burst_times']
for bt in burst_times:
    if xlims[0] <= bt <= xlims[1]:
        axs[1].axvline(bt, color='r', ls='--', lw=1, alpha=0.4)

plt.tight_layout()

# --- IMPORTANTE: SALVATAGGIO PER ARIES ---
grafico_target = os.path.join(DATA_DIRS, "target_data_check.png")
plt.savefig(grafico_target, dpi=300)
plt.close() 

print("[OK] Grafico salvato in: " + str(grafico_target))

# --- 5. DEFINIZIONE E PRE-PROCESSING DELL'OSSERVAZIONE TARGET ---
print("\n[INFO] Pre-processing dell'osservazione per l'IA...")

# Estraiamo il dataframe con le statistiche calcolate
df_xos = spikes_analyzed[0]

# Pre-processing: logaritmi e trasformazioni per uniformare le scale
df_xos_preproc, _, _, _ = dist_utils.preproc_dataframe(
    df_xos,
    posterior.x_bounds_and_transforms,
    drop_nans=False,
    replace_infs=True,
)

# Estraiamo i valori numerici puri per le feature richieste
xo = df_xos_preproc.loc[0][cols_features].values

# Trasformazione finale: Standardizzazione e conversione in Tensor di PyTorch
xo_tensor = posterior.x_standardizing_func(Tensor(xo[None, :]))

print("[OK] Osservazione processata con successo!")
print("[INFO] Forma del Tensor: " + str(xo_tensor.shape))
print("[INFO] Valori standardizzati caricati correttamente.")

# Salvataggio veloce per sicurezza
np.save(os.path.join(DATA_DIRS, "xo_tensor_debug.npy"), xo.astype(float))


# --- 6. INFERENCE (L'IA GENERA I PARAMETRI) ---
print("\n[INFO] Avvio della fase di Inference...")

# Impostiamo il seme per la riproducibilita
batch_seed = 20241121
data_utils.set_all_seeds(batch_seed)

n_samples = 20 

# Configurazione del campionamento
cfg_sample = {
    "name": "demo_NPE",
    "oversample_factor": 200, 
    "do_sample_map": False,
    "do_sample_pmean": False,
}

print("[INFO] La Normalizing Flow sta cercando i " + str(n_samples) + " set di parametri migliori...")


start_inf = time()

df_samples, samples_dict = inferer.sample_from_posterior(
    posterior=posterior,
    prior=posterior,
    num_samples=n_samples,
    x_o=xo_tensor,
    cfg_algorithm=cfg_sample,
)

print("[OK] Inference completata in " + str(round(time() - start_inf, 2)) + " secondi.")
print("[INFO] Ecco i parametri generati per i primi modelli:")
print(df_samples.head())

# Salvataggio dei parametri in formato Europeo
# Salvataggio dei parametri in formato Europeo e arrotondati a 6 decimali
nome_file_csv = os.path.join(DATA_DIRS, "parametri_generati_IA.csv")
df_samples.to_csv(nome_file_csv, sep=';', decimal=',', float_format='%.8f', index=False)
print("[OK] Parametri salvati (formato Europeo) in: " + str(nome_file_csv))

# --- 7. VISUALIZZAZIONE PARAMETRI GENERATI ---
from automind.sim.default_configs import MKI_pretty_param_names

print("\n[INFO] Generazione grafico della distribuzione dei parametri...")

# 1. Recuperiamo i limiti (min/max) dei parametri per scalare correttamente il grafico
_, theta_minmax = dist_utils.standardize_theta(posterior.prior.sample((1,)), posterior)

# 2. Creiamo una figura grande (10 righe x 3 colonne per i 28 parametri)
fig, axs = plt.subplots(10, 3, figsize=(15, 20)) 

# 3. Disegniamo la distribuzione dei nostri 20 campioni
# Usiamo df_samples[posterior.names].values per essere certi di prendere solo i numeri
plot_utils.plot_params_1D(
    df_samples[posterior.names].values,
    theta_minmax,
    MKI_pretty_param_names,
    (fig, axs),
    color="k",
    draw_canvas=True,
    draw_kde=False, # Solo i punti reali
    draw_samples=True,
    labelpad=12,
    draw_median=False,
    sample_ms=5,    
    sample_alpha=0.6,
)

plt.tight_layout()

# SALVATAGGIO
grafico_params = os.path.join(DATA_DIRS, "distribuzione_parametri_1D.png")
plt.savefig(grafico_params, dpi=300)
plt.close()

print("[OK] Grafico dei parametri salvato in: " + str(grafico_params))
print("[INFO] Ogni puntino nero rappresenta uno dei 20 modelli candidati.")



# --- 8. PREPARAZIONE DEI PARAMETRI PER IL SIMULATORE ---
print("\n[INFO] Configurazione dei seed e delle finestre di analisi...")

# 1. CONVERSIONE SICURA (Fondamentale per Brian2 su Aries)
# Trasformiamo solo le colonne dei parametri in float64. 
# Questo NON cambia i valori, ma toglie il tipo "object" che blocca Brian2.
for col in posterior.names:
    df_samples[col] = pd.to_numeric(df_samples[col], errors='coerce').astype(float)

# 2. GENERAZIONE SEED
random_seeds = np.sort(np.random.choice(a=int(n_samples * 100), size=n_samples, replace=False))

# 3. INSERIMENTO SEED
# Usiamo i nomi completi delle colonne richiesti dal dizionario dei parametri
df_samples.insert(loc=0, column="params_settings.batch_seed", value=batch_seed)
df_samples.insert(loc=1, column="params_settings.random_seed", value=random_seeds)

# 4. IMPOSTAZIONE FINESTRA ANALISI
params_dict['params_analysis']['analysis_window'] = [0.1, None]

# 5. CREAZIONE LISTA PER IL SIMULATORE
print("[INFO] Generazione della lista dei parametri per il simulatore...")
params_dict_run = data_utils.fill_params_dict(
    params_dict, 
    df_samples, 
    posterior.as_dict, 
    n_samples
)
print("[OK] Parametri pronti e verificati come numerici.")

# --- 9. ESECUZIONE SIMULAZIONI IN PARALLELO (Aries Power) ---
from multiprocessing import Pool
import uuid

# Gestione Cache Brian2 (Percorso unico per evitare conflitti)
cache_path = os.path.join(BASE_PATH, ".cache_aries")
b2_interface.clear_b2_cache(cache_path)
b2_interface.set_b2_cache(cache_path, True)

# Funzione "wrapper" per gestire la simulazione in parallelo in sicurezza
def run_single_simulation(params):
    # Ogni processo crea la sua mini-cache temporanea per non calpestarsi i piedi
    unique_cache = os.path.join(BASE_PATH, ".cache_tmp_" + str(uuid.uuid4().hex))
    b2_interface.set_b2_cache(unique_cache, True)
    try:
        res = runners.run_simulator(params)
    finally:
        # Pulizia immediata della cache temporanea per non riempire il disco
        b2_interface.clear_b2_cache(unique_cache)
    return res

# Recuperiamo il numero di CPU assegnate da Slurm
num_cpus = int(os.environ.get('SLURM_CPUS_PER_TASK', 1))
print("\n[INFO] LANCIO DI " + str(n_samples) + " SIMULAZIONI SU " + str(num_cpus) + " CORE IN PARALLELO...")



start_time = time()

# Apriamo il "Pool" di lavoratori (CPU)
with Pool(processes=num_cpus) as pool:
    sim_collector = pool.map(run_single_simulation, params_dict_run)

print("[OK] Tutte le simulazioni completate in " + str(round(time() - start_time, 2)) + " secondi!")

# Pulizia finale della cache principale
b2_interface.clear_b2_cache(cache_path)

# --- 10. CALCOLO DELLE FEATURE E CLASSIFICA ---
print("\n[INFO] Analisi dei risultati e calcolo della somiglianza...")

# Estraiamo le caratteristiche (burst, rate, ecc.) da ogni simulazione
results_collector = [
    analysis_utils.compute_summary_features(sims[1], sims[0]) 
    for sims in sim_collector
]

# Prepariamo una matrice per confrontare i dati (inizializzata con Infinito)
model_stats = np.ones((n_samples, len(cols_features))) * np.inf

for i_sim, rc in enumerate(results_collector):
    # Se il modello ha prodotto dei burst, estraiamo i valori delle feature
    if not rc['summary_bursts'][cols_features].empty:
        model_stats[i_sim, :] = rc['summary_bursts'][cols_features].values

# CLASSIFICA: Ordiniamo i modelli in base alla distanza dal dato reale (xo)
# Usiamo la distanza logaritmica per normalizzare le scale
ordered = np.argsort(np.abs(np.log10(model_stats) - xo).sum(axis=1))

print("[OK] Classifica completata. Il modello migliore  e' il #" + str(ordered[0] + 1)) 

# --- 11. GENERAZIONE DEI GRAFICI DI CONFRONTO ---
print("\n[INFO] Generazione dei grafici di confronto (Top 10 modelli)...")

xlims = [0, 200]    # Visualizziamo i primi 200 secondi
every_other = 200   # Densita del raster per non appesantire il PDF/PNG

# Usiamo l'ordine della classifica per mostrare i migliori per primi
for i_, i_sim in enumerate(ordered[:10]):
    # Creiamo una griglia 2x2: 
    # [Modello Raster] | [Reale Raster]
    # [Modello Rate]   | [Reale Rate]
    fig, axs = plt.subplots(2, 2, figsize=(15, 10))
    ax1, ax3, ax2, ax4 = axs.flatten()

    # --- COLONNA SINISTRA: MODELLO SIMULATO (IA) ---
    plot_utils._plot_raster_pretty(
        sim_collector[i_sim][1], XL=xlims, every_other=every_other, fontsize=8, ax=ax1
    )
    plot_utils._plot_rates_pretty(
        results_collector[i_sim]["pop_rates"],
        XL=xlims,
        pops_to_plot=["avgpop_rate"],
        ylim_past=10000,
        fontsize=8,
        ax=ax2,
        color="k"
    )
    ax2.set_ylabel("Rate (Simulato)", labelpad=-5)
    ax1.set_title("MODELLO IA #" + str(i_sim+1) + " (Rango: " + str(i_+1) + ")", fontsize=12, fontweight='bold')

    # --- COLONNA DESTRA: DATO REALE (TARGET) ---
    plot_utils._plot_raster_pretty(
        spikes_dict, XL=xlims, plot_inh=False, every_other=50, fontsize=8, ax=ax3
    )
    plot_utils._plot_rates_pretty(
        spikes_analyzed[1],
        XL=xlims,
        pops_to_plot=["avgpop_rate"],
        fontsize=8,
        ax=ax4,
        color="k"
    )
    ax3.set_title("DATO REALE (Target)", fontsize=12, fontweight='bold')
    
    # Pulizia etichette per non sovrapporle
    ax3.set_ylabel(None)
    ax4.set_ylabel(None)

    plt.tight_layout()
    
    # SALVATAGGIO NELLA CARTELLA RISULTATI
    nome_file = os.path.join(OUT_DIR, "confronto_finale_rango_" + str(i_+1) + ".png")
    plt.savefig(nome_file, dpi=300)
    plt.close() # Fondamentale per non esaurire la memoria RAM di Aries
    print("[OK] Grafico salvato: " + str(nome_file))

print("\n--- TUTTO COMPLETATO CON SUCCESSO! ---")
# --- 12. ESPORTAZIONE EXCEL DEI TOP 10 MODELLI (CLASSIFICA FINALE) ---
print("\n[INFO] Creazione dell'Excel definitivo per i Top 10 modelli...")

try:
    # REQUISITO 2: Selezioniamo SOLO i 10 migliori modelli usando l'array 'ordered'
    top_10_indices = ordered[:10]
    df_top10 = df_samples.iloc[top_10_indices].copy()

    # REQUISITO 3: Sistemiamo i nomi!
    # Aggiungiamo il Rango (1, 2, 3...)
    df_top10.insert(0, 'Rango', np.arange(1, 11))
    
    # Aggiungiamo il nome reale della simulazione per capire a quale riga del file originale corrisponde
    # (Aggiungiamo +1 perché Python conta da 0, ma noi umani contiamo da 1)
    nomi_puliti = ['Simulazione #' + str(idx + 1) for idx in top_10_indices]
    df_top10.insert(1, 'Nome_Simulazione', nomi_puliti)
    
    # Rimuoviamo la vecchia colonna inutile "inference.type" con i nomi brutti
    if 'inference.type' in df_top10.columns:
        df_top10 = df_top10.drop(columns=['inference.type'])

    # REQUISITO 1: Convertiamo TUTTO in numeri puri per sistemare le virgole.
    # Escludiamo le prime due colonne (Rango e Nome) perché quelle sono testo/interi!
    colonne_parametri = df_top10.columns[2:] 
    df_top10[colonne_parametri] = df_top10[colonne_parametri].apply(pd.to_numeric, errors='coerce')

    # Salvataggio con la combo vincente: virgole, punto e virgola, 6 decimali
    nome_file_top10 = os.path.join(OUT_DIR, "Top_10_Parametri_Migliori.csv")
    df_top10.to_csv(nome_file_top10, sep=';', decimal=',', float_format='%.6f', index=False)

    print(f"[OK] File dei 10 migliori modelli salvato in: {nome_file_top10}")
    print("     -> Rango da 1 a 10, Nomi puliti e virgole perfette su tutte le 28 colonne!")

except Exception as e:
    print(f"[ERRORE] Qualcosa e andato storto nel salvataggio Top 10: {e}")

print("\n--- TUTTO COMPLETATO CON SUCCESSO! ---")