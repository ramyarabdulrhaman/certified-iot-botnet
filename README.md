# certified-iot-botnet

Python code, trained models and experimental results for IoT botnet detection with monotone models that added traffic cannot evade.

## Folders
| Folder | Content |
|---|---|
| `Source_Code` | Numbered scripts, run in order |
| `Models` | Monotone models per device or capture, and seed |
| `Results` | One JSON file per run, stored scores (NPZ), summary and verification files |
| `Tables` | Results per device and capture (CSV) |

## Data
The datasets are not included.

| Dataset | Link | Expected location |
|---|---|---|
| N-BaIoT | https://doi.org/10.24432/C5RC8J | `Dataset/raw/nbaiot/<device>/` with `benign_traffic.csv`, `gafgyt_attacks.rar`, `mirai_attacks.rar` |
| IoT-23 (labelled Zeek logs) | https://doi.org/10.5281/zenodo.4743746 | `Dataset/raw/iot23/<capture>.conn.log.labeled` |

Of the 23 IoT-23 captures, the 14 with an available labelled log below 0.9 GB were used.

## Run
```
pip install -r requirements.txt
cd Source_Code
python 01_prepare_data.py nbaiot
python 01_prepare_data.py iot23
python test_theory.py             # additivity of damped sums, monotonicity of the models
python run_all.py 3               # all main runs and ablations; finished runs are skipped
python 06_uncertifiable.py        # host-stream weights
python 07_followup.py nbaiot      # Hybrid-AE
python 07_followup.py iot
python 04_figures.py              # numbers.json, tables, plots
python 05_verify.py               # recomputation from the scores, certificate checks
python 08_device_tests.py         # comparison of detectors over the nine devices
```
`run_all.py` skips runs that already have a file in `Results`. Move those files away to repeat the runs. It uses a Windows memory check.

## Notes on the experiments
- Hybrid-Adv was added after the first two N-BaIoT device runs had been inspected.
- Hybrid-AE was defined after all test results were known, so it is exploratory.
- Added traffic is merged at the level of statistics or flow records. It was not replayed on a live network.

## Environment
Python 3.12, Windows 11, Intel i9-9980HK, 16 GB RAM, NVIDIA RTX 2080 Max-Q (8 GB).

## Licence
The code is released under the MIT License (see `LICENSE`). The datasets keep their own licences.
