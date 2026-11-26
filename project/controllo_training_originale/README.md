# Controllo specifico del training originale

Input attesi, compressi, in /scratch1/fmanisi/automind_sara_test:
training.zip e heldout.zip scaricati dal deposito AutoMIND. Il manifesto ARCHIVES.json
registra dimensioni e SHA256 delle copie locali. La verifica degli hash integrali
viene eseguita nel job prima e dopo l'analisi, non sul nodo di login.

Caricare anche controllo_training_originale_v1.zip nella stessa cartella e lanciare:

```bash
cd /scratch1/fmanisi/automind_sara_test && unzip -n controllo_training_originale_v1.zip && bash controllo_training_originale_v1/avvia_originale.sh
```

Un job: 2 CPU, 16 GB, limite 2 ore. Nessuna simulazione e nessun addestramento.
Il preflight controlla import AutoMIND nello stesso ordine del benchmark riuscito,
presenza e dimensioni degli archivi e sorgenti del riferimento prima di sbatch.
Il CSV training di 7.814.423.537 byte viene letto direttamente dallo ZIP a blocchi
da 10000 righe, selezionando le sole colonne necessarie. Limite CSV 10 GiB.
Non viene eseguita alcuna scansione generale delle cartelle.

Output: report_training_originale_da_condividere.tar.gz nella cartella nuova
stampata dal launcher. Inviare questo archivio al termine. Se il preflight fallisce,
inviare il testo del terminale. Non usare i vecchi launcher training v1/v2/v3.

## Confronto

Prima vengono ripetuti i controlli gia riusciti: riferimento ufficiale a 250 s
mediante compute_spike_burst_features e calibrazione morfologica a 200 s.
Poi il riferimento viene ricalcolato a 200.1 s con compute_summary_features,
la procedura ufficiale per le statistiche delle simulazioni. Si usa la configurazione
di analisi aggiornata fornita nell'heldout, salvandola e confrontandola con Demo2.
Si disabilitano solo ISI, PSD e PCA, che sono output indipendenti non necessari.
Le impostazioni burst restano quelle fornite. Questa configurazione e una ipotesi
documentata di confronto: NON prova che ogni batch del training usasse le stesse
impostazioni o gli stessi parametri fissi. I nuovi valori di riferimento possono
differire da quelli a 250 s; il controllo ufficiale a 250 s resta distinto.

Il conteggio congiunto richiede: 28 parametri finiti, durata 200.1 s, early_stopped
esplicitamente falso, almeno 3 burst, intervallo/larghezza/offset positivi, CV >=0,
due feature morfologiche finite e non negative. Il numero di sottopicchi negativo
e trattato come valore non interpretabile, non come dinamica biologica.

Tolleranze esplorative primary:
- IBI medio, larghezza media e offset: rapporto entro 1/1.25 e 1.25.
- CV: differenza assoluta <=0.1.
- burst_mean_fr_mean: differenza assoluta <=0.1.
- burst_numsubpeaks_mean: differenza assoluta <=1.

Le varianti strict e lenient moltiplicano rispettivamente per 0.75 e 1.5 le scale
degli errori, compresa la scala logaritmica dei rapporti. Devono passare TUTTE le
sei condizioni. Queste soglie, dichiarate prima della lettura completa, NON sono
intervalli statistici o tolleranze biologiche validate. Non equivalgono al precedente
test sul profilo completo: il training non contiene raw.

Si salvano fino a 20 righe con minimo errore peggiore sulle sei feature, 20 vicine
nel timing e 20 controlli uniformi, deduplicando gli indici. Possono esserci righe
in shortlist che NON passano le tolleranze. Nessun buon valore compensa una grande
violazione. Si conservano parametri, batch/seed e criteri di selezione per una
eventuale risimulazione successiva. Non viene simulato nulla automaticamente.

Il dataset heldout resta escluso dal confronto col target, dal ranking e dalla
selezione. Si verificano schema e CRC; si usano soltanto i metadati di configurazione
e prior forniti nel suo archivio. Il successivo test indipendente sulle righe heldout
resta da progettare. Il prior viene confrontato per nomi/ordine dei parametri;
la sua equivalenza completa con il training non e dichiarata automaticamente.

## Interpretazione e limiti

Se esistono righe congiuntamente vicine, esse sostengono una prova successiva,
non dimostrano che un nuovo posterior ricostruira plateau, coda o risalite.
Verificare prima le configurazioni di generazione, poi eventualmente risimulare
pochi circuiti con piu semi. Se non esistono corrispondenze, riferire gli scostamenti
e la sensibilita ai criteri; non concludere impossibilita del modello.

Le altre statistiche (altezza, correlazione interna, variabilita) restano descrittive.
Onset medio e ridondante rispetto a larghezza e offset. Altezza per elettrodo
e per neurone simulato non automaticamente equivalente.

Il riepilogo generale riusa training_core: i campi legacy chiamati target_250s
contengono QUI i valori del target a 200.1 s, come specificato nell'output.
Il riepilogo generale ammette durate >=200 s; i conteggi congiunti separati
richiedono 200.1 s. Min/max e conteggi sono completi, quantili approssimati da
reservoir uniforme di 5000 righe. Il numero totale di righe viene contato e non
assunto uguale a un milione. Il solo nome del file non valida la provenienza.

Moduli matematici, controllo del riferimento e lettore streaming riutilizzati
dal pacchetto v3 gia funzionante. AutoMIND/HPC non sono disponibili sul PC:
i controlli reali vengono eseguiti nel cluster prima dell'analisi della tabella.
