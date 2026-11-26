# Historical package inputs

This inventory compares the exported files with the packages' original `SHA256SUMS` records.
A missing path requires the matching input or historical snapshot before the package verifier can pass.
A hash difference indicates that the available source bytes differ from the archived expectation.
For v4.3, the standalone detector can run on synthetic data independently of the complete HPC bundle.

| Package | Missing from repository | Present with a different SHA-256 |
| --- | --- | --- |
| `project/confronto_contesto_v1` | `PROTOCOLLO.json`<br>`reale_ipsc_div20_spikes_window.npz`<br>`reale_sara_glut_spikes_window.npz`<br>`utsa_01_fired.npz`<br>`utsa_02_fired.npz`<br>`utsa_03_fired.npz`<br>`utsa_04_fired.npz`<br>`utsa_05_fired.npz`<br>`utsa_06_fired.npz`<br>`utsa_07_fired.npz`<br>`utsa_08_fired.npz` | — |
| `project/confronto_contesto_v1_fix1` | `PROTOCOLLO.json`<br>`reale_ipsc_div20_spikes_window.npz`<br>`reale_sara_glut_spikes_window.npz`<br>`utsa_01_fired.npz`<br>`utsa_02_fired.npz`<br>`utsa_03_fired.npz`<br>`utsa_04_fired.npz`<br>`utsa_05_fired.npz`<br>`utsa_06_fired.npz`<br>`utsa_07_fired.npz`<br>`utsa_08_fired.npz` | — |
| `project/confronto_contesto_v1_fix2` | `PROTOCOLLO.json`<br>`reale_ipsc_div20_spikes_window.npz`<br>`reale_sara_glut_spikes_window.npz`<br>`utsa_01_fired.npz`<br>`utsa_02_fired.npz`<br>`utsa_03_fired.npz`<br>`utsa_04_fired.npz`<br>`utsa_05_fired.npz`<br>`utsa_06_fired.npz`<br>`utsa_07_fired.npz`<br>`utsa_08_fired.npz` | — |
| `project/confronto_v43_filtro_v1` | `reale_ipsc_div20_spikes_window.npz`<br>`reale_sara_glut_spikes_window.npz`<br>`utsa_01_fired.npz`<br>`utsa_02_fired.npz`<br>`utsa_03_fired.npz`<br>`utsa_04_fired.npz`<br>`utsa_05_fired.npz`<br>`utsa_06_fired.npz`<br>`utsa_07_fired.npz`<br>`utsa_08_fired.npz` | — |
| `project/inventario_utsa_v1` | `simulazioni_forma.csv` | — |
| `project/rimisura_v43_v1` | `fase2_righe.json`<br>`fixture_utsa_base_counts.npz`<br>`reale_ipsc_div20_spikes_window.npz`<br>`reale_sara_glut_spikes_window.npz` | — |
| `project/vicini_cv_dopo20_v1` | `reale_ipsc_div20_spikes_window.npz`<br>`reale_sara_glut_spikes_window.npz` | — |

Checked 71 historical package manifests. 64 match all their listed files in this snapshot.
