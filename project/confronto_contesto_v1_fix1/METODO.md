# Regola esplorativa congelata

La soglia assoluta e **T = b + kappa × s**; il punteggio e
**S = (media centrale - b) / s**. Kappa e fisso per tutte le tracce; fondo b,
variabilita s e durata decisionale dipendono dal contesto. Nessun CV, IBI,
conteggio desiderato, distanza da Sara o annotazione entra nella decisione.

1. Matrice binaria a 100 ms: ogni unita conta al massimo uno nel bin.
2. Proposte non sogliate delle due scale native v4.2/v4.1; possono gia avere
   raggruppato massimi. Durate brevi 0.2/0.4/0.8/1.6 s; lunghe 1.6/3.2/6.4 s.
   Per ogni durata si massimizza la media centrale entro 0.3/1 s dal picco
   proposto. Non si cerca una nuova proposta per ogni fluttuazione.
3. Finestre laterali lunghe max(6 s, 4 × durata), esclusi nucleo e guardia
   di 0.3 s. Medie sulla medesima durata, a passi di mezza durata. Il fondo b
   e il maggiore delle mediane dei due lati. Servono almeno due finestre
   per lato e almeno max(1 s, durata) di contesto per lato.
4. Variabilita locale: massimo delle due MAD laterali, moltiplicate per 1.4826.
5. Attivita lenta globale: occupazione filtrata con sigma 10 s, cinque regimi
   quantili. Alla stessa durata si calcola il residuo (media centrale meno
   attivita lenta) nei bin dello stesso regime del fondo b, esclusa la
   vicinanza del candidato. La MAD robusta fornisce la variabilita globale.
   Con meno di 30 celle si usa il pool globale, registrando il fallback;
   se neppure quello basta il test e non valutabile. Le celle sovrapposte
   non sono repliche indipendenti: questa MAD non e un errore standard.
6. Pavimento indipendente per N unita e m bin:
   **sqrt(max(b × (1-b/N), 1) / m)**. E un riferimento Bernoulliano, non
   un limite per reti correlate. La variabilita usata s e il massimo tra
   pavimento, componente locale e globale. La calibrazione empirica conserva
   l'intera procedura, senza presumere un p-value Poisson esatto.
7. Supporto di rete: per ogni unita, eccesso positivo della media centrale
   rispetto al maggiore dei due fondi laterali di quell'unita. Se gli eccessi
   sono d_i, **N_eff = (somma d_i)^2 / somma(d_i^2)**; richiesto >= 2.
   Unita semplicemente attive sul fondo non sono prova di un burst di rete.
8. Si sceglie la durata con S maggiore tra quelle positive e con supporto.
   Rimozione duplicati prima del taglio: ordine decrescente di S, conflitto
   per centri entro 0.4 s oppure sovrapposizione >50% del nucleo piu breve.
   A parita di score prevale la scala breve. Non e un refrattario di 1.5 s.
9. La calibrazione ordina gli score gia preselezionati dei 48 negativi.
   Budget A=floor(0.1 × minuti totali); kappa e lo score di indice A
   nell'ordine decrescente, contando da zero; si accetta strettamente S>kappa.
   Se i candidati non superano A, kappa=0. Pareggi rendono il taglio piu
   conservativo. Nessuna nuova calibrazione per registrazione.

E un'analisi **offline**: usa entrambi i lati e tutta la traccia. Finestre
dense o burst molto estesi possono contaminare il fondo e causare perdite.
Le simulazioni negative definiscono operativamente derive e cambiamenti di
stato; non stabiliscono una definizione universale di burst biologico.
Il drive condiviso rapido rimane challenge senza etichetta.

Un candidato senza contesto e non testabile, non un vero negativo dimostrato.
Il nuovo nucleo serve a decidere: larghezze/offset continuano a usare la
geometria proposta e le formule MK1 sul rate ufficiale. Una durata scelta
non e automaticamente una nuova misura fisiologica della durata del burst.

I file detector_contesto.py e null_contesto.py sono fissati con hash nel
protocollo dopo la fattibilita sui dati gia visti. I semi futuri sono
disgiunti e non vengono usati per scegliere kappa o cambiare la regola.
