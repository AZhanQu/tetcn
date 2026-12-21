# Learning-rate transfer, training speed and 10M CPU measurements (Dec 21, 2026)

Scripts read the live runs folder (`$TETCN_RUNS`); only points with all 15 fits count. "Within 1 SD" = the point's mean
validation capture-balanced macro F1 is within one standard deviation (of the best point's fits) of the setting's best point.

## Rates across datasets (`transfer.py`)
| Rates from | Scored elsewhere | Exactly best | Within 1 SD | Mean F1 lost | Worst |
|---|---|---|---|---|---|
| TLS-Year22 | 76 of 122 | 52 | 68 (89%) | 0.0014 | 0.018 |
| QUIC22 | 74 of 122 | 51 | 67 (91%) | 0.0020 | 0.048 |
| CC25 | 28 of 120 | 5 | 6 (21%) | 0.10 | 0.50 |

TLS-Year22 <-> QUIC22: within 1 SD in 59 of 61 / 59 of 59 shared settings (mean loss 0.0002-0.0003). At 1M the 7 settings whose
chosen rates differ all have a rate within 1 SD on both datasets. Basis of the user's Dec 21 decision: QUIC 10M settings start at
TLS-Year22's chosen 10M rate and check one round of neighbours.

## Rates from base models to hybrids (`components.py`)
- The encoder part of every hybrid chose exactly its base Transformer's rate (causal Transformer for causal hybrids): 60/60 on TLS/QUIC.
- Component point (each part at its base model's chosen rate): TETCN and causal TETCN within 1 SD 18/18; all hybrids at 1M 23/24
  (mean loss 0.0002).
- Pattern point (GDN part at base GDN / 3, TCN part at base TCN x 3): fine for iGDNTE (10/12, 9/12) but poor for the three-part
  GDN-TETCN hybrids (5/12, 4/12), so the 10M plan starts hybrids at the component point.
- Base models: 1M best = 100K best / 3 in 15/16; 10M GDN = 1M / 9 on both datasets.

## Training speed (`speed.py`)
QUIC22 and TLS-Year22 train at the same speed (s/epoch ratio 1.00 on GPU, 1.03 on CPU; best epoch ~113-119 of 120). CC25 epochs
take 0.23-0.41x as long (64 steps per epoch vs 1,024; 18K training windows).

## 10M on CPU (`measure.py`, `measure_cpu.sbatch`, results in `measure_cpu_results.jsonl`)
One short fit per new model in the CPU 10M job shape (4 CPUs, 16000 MB, wheat nodes). All fit in memory; peak 14.3 GB
(GDN-TETCN, context 30). Hours per 120-epoch fit on 4 CPUs: TCN 54/102, Transformer 105/196, causal Transformer 106/169,
TETCN 91/171, causal TETCN 111/211, GDN-TETCN 255/589, causal GDN-TETCN 266/483 (context 15/30).

Plan for tuning all ten models at 10M: `../2026-12-21_10m_all_models_plan.md` (not live yet).
