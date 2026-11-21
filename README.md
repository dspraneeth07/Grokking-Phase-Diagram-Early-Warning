# When Does a Network Grok? A Preregistered Phase Diagram and Early-Warning Evaluation on Modular Arithmetic

Code, data audit, preregistration and every result file for the paper

> Dhadi Sai Praneeth Reddy. *When Does a Network Grok? A Preregistered Phase Diagram and Early-Warning Evaluation on Modular Arithmetic.* Preprint, 2026. [PDF](paper/paper.pdf)

Dhadi Sai Praneeth Reddy · Department of Computer Science and Engineering, Vasavi College of Engineering, Hyderabad, India · dspraneeth07@gmail.com · ORCID [0009-0002-1272-4666](https://orcid.org/0009-0002-1272-4666)

Keywords: grokking, delayed generalization, weight decay, modular arithmetic, progress measures, early warning, survival analysis, preregistration

## The question

Small transformers trained on modular arithmetic fit their training set within a few hundred updates and generalise thousands of updates later ("grokking"). This study measures the delay as a time-to-event outcome over a preregistered grid (weight decay × training fraction × operation, five seeds per cell), keeps every run, treats runs that do not grok within 100,000 updates as censored, and tests the weight norm and the Fourier concentration of the embedding as causal early-warning alarms.

<p align="center"><img src="paper/figures/trajectories.png" alt="Addition, f = 0.3: training and test accuracy for five seeds per weight decay" width="92%"></p>

## Results

| Hypothesis | Verdict | Evidence |
|---|---|---|
| H1: weight decay 1.0 shortens the delay against 0.1 | **Supported** | 15 of 15 pairs shorter, median 13,500 updates, p = 0.0003 |
| H2: the weight norm falls before generalisation (unmirrored pairs) | **Supported** | 31 of 45 runs (69%), p = 0.008; fails on raw test accuracy (44%) |
| H3: a norm or Fourier alarm is useful | **Refuted** | False-positive rates 73%, 73%, 50% (bound 20%) |

<p align="center"><img src="paper/figures/phase_diagram.png" alt="Phase diagram" width="92%"></p>

- No run without weight decay groks; with decay, the step of grokking scales close to 1/(ηλ) in every operation and fraction (exploratory).
- The Fourier concentration of the embedding rises in proportion to the coming delay; the norm alarm fires a few hundred updates after memorisation in nearly every run.
- A stopping rule on the training loss would have ended 80% of the runs that later grok.

All verdicts, tables and negative findings are in the paper.

| | |
|---|---|
| Preregistration | Hash `ddbdf247…` in `metadata.yaml`; the run refuses to start without it |
| Compute | 285 runs, 12.7 M updates; 18.4 h of group training time on one RTX 5070 Ti Laptop GPU |

## Repository layout

| Path | Contents |
|---|---|
| `src/grokwatch/` | The package: data generation and audit, training, evaluation, statistics, figures. `cli.py` is the entry point |
| `tests/` | Unit tests on synthetic data (no download, no GPU) |
| `PREREGISTRATION.md` | The protocol. The block between `FROZEN:BEGIN` and `FROZEN:END` was fixed before the main session |
| `config.yaml` | The configuration of the paper's session (hashed together with the frozen block) |
| `config.small.yaml` | A small smoke-test configuration that runs in minutes |
| `metadata.yaml` | The recorded preregistration hash, checked before a full run |
| `results/gpu-session-1/` | The session reported in the paper; `analysis.json` holds the confirmatory analysis |
| `results/` | Data audit (`data_audit.json`), results table, splits |
| `figures/` | Figures produced by the package |
| `paper/` | The manuscript (`paper.pdf`), its LaTeX source and the scripts that write every number, table and figure |
| `requirements.txt` | Exact package versions used for the paper |

## Setup

Python 3.14 (the version used for the paper; the pinned packages need a recent Python). A CUDA GPU is strongly recommended: the 285 runs took 18.4 hours of group training time on one RTX 5070 Ti Laptop GPU (several groups ran in parallel; use `--groups` to split the work across processes). The code runs on CPU too, much more slowly.

```bash
git clone https://github.com/dspraneeth07/grokking-phase-diagram-early-warning.git
cd grokking-phase-diagram-early-warning
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## 1. Run the tests

```bash
python -m pytest tests
```

The tests use synthetic inputs and finish in about half a minute on a CPU.

## 2. Check the preregistration hash

```bash
cd src
python -m grokwatch.cli hash
```

This prints the SHA-256 of the frozen part of `PREREGISTRATION.md` together with `config.yaml`. It must equal

```
ddbdf2478dbb96b59e30f2d5b565013ffd5882c74e78bd49d4fcb426beffa821
```

the value recorded in `metadata.yaml`. If one character of the frozen protocol or the configuration changes, the hash
changes and a full run refuses to start.

## 3. Generate the data and the splits

```bash
python -m grokwatch.cli audit
```

Generates the three arithmetic tables modulo 97 and every training split, and writes their SHA-256 hashes to `results/data_audit.json` and `results/splits.json`. Nothing is downloaded.

## 4. Quick smoke test (a few minutes on a laptop GPU)

```bash
python -m grokwatch.cli run     --config ../config.small.yaml --out ../results/smoke
python -m grokwatch.cli analyse --config ../config.small.yaml --out ../results/smoke
```

This only checks that the whole pipeline works on your machine. The smoke configuration uses far fewer runs and
much less training, so the verdicts and sanity flags it prints are not meaningful; use step 5 or 6 for the paper's results.

## 5. Full reproduction of the paper's session

```bash
python -m grokwatch.cli run     --config ../config.yaml --out ../results/my-session
python -m grokwatch.cli analyse --config ../config.yaml --out ../results/my-session
python -m grokwatch.cli figures --out ../results/my-session
python -m grokwatch.posthoc ../results/my-session                    # exploratory analyses (Section 6)
```

`analyse` prints the verdict for each preregistered hypothesis; compare it with `results/gpu-session-1/analysis.json`.

Trained weights are not included (226 MB); the per-run logs in `results/gpu-session-1/logs/` contain every quantity the analysis uses.

## 6. Re-check the paper without re-training

Every number in the paper is computed from the saved session, so the analysis can be checked without any training:

```bash
python -m grokwatch.cli analyse --config ../config.yaml --out ../results/gpu-session-1
python -m grokwatch.posthoc ../results/gpu-session-1
cd ../paper
python generate.py                          # numbers, tables and figures from results/gpu-session-1
```

## 7. Rebuild the PDF

```bash
cd paper/tmlr
pdflatex -jobname=paper "\def\PREPRINT{1}\input{main}"
bibtex paper
pdflatex -jobname=paper "\def\PREPRINT{1}\input{main}"
pdflatex -jobname=paper "\def\PREPRINT{1}\input{main}"
```

Uses the TMLR style files in `paper/tmlr/`. Without `\def\PREPRINT{1}` the anonymous review version is produced.

## What reproduces exactly

| Output | Reproducibility |
|---|---|
| Data tables and splits | Exact: SHA-256 recorded in `results/data_audit.json` and `results/splits.json` |
| Data splits | Exact: fixed seeds, independent of the run seed |
| Accuracies | Identical on the same hardware, library versions and thread count; small floating-point differences across machines |
| Intervals and verdicts | Exact given the saved per-run results (fixed bootstrap seed) |
| Timings | Depend on the machine |
| Tables, figures and paper numbers | Exact given `analysis.json` |

## Citation

```bibtex
@misc{grokkingphasediagramearlywarning2026,
  author = {Dhadi Sai Praneeth Reddy},
  title  = {When Does a Network Grok? A Preregistered Phase Diagram and Early-Warning Evaluation on Modular Arithmetic},
  year   = {2026},
  url    = {https://github.com/dspraneeth07/grokking-phase-diagram-early-warning}
}
```

See also `CITATION.cff`.

## Licence

Code: Apache-2.0 (`LICENSE`). Paper, figures and documentation: CC-BY-4.0. The dataset keeps its own licence.

## Contact

Dhadi Sai Praneeth Reddy, dspraneeth07@gmail.com
