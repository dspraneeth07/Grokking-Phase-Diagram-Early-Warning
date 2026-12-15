<div align="center">

<img src="assets/logo.svg" width="116" alt="GrokWatch logo">

<h1>When Does a Network Grok? A Preregistered Phase Diagram and Early-Warning Evaluation on Modular Arithmetic</h1>

<p><em>A preregistered phase diagram of grokking on modular arithmetic, with survival analysis of the delay and an evaluation of early-warning alarms.</em></p>

<p>
<a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white" alt="Python: 3.14"></a>
<a href="tests/"><img src="https://img.shields.io/badge/Tests-53%20passing-2ea44f" alt="Tests: 53 passing"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-0a7bbb" alt="License: Apache 2.0"></a>
</p>

<p><a href="#summary">Summary</a> &nbsp;|&nbsp; <a href="#method">Method</a> &nbsp;|&nbsp; <a href="#result">Result</a> &nbsp;|&nbsp; <a href="#reproduce">Reproduce</a> &nbsp;|&nbsp; <a href="#repository-layout">Layout</a> &nbsp;|&nbsp; <a href="#citation">Citation</a> &nbsp;|&nbsp; <a href="#license">License</a></p>

</div>

---

## Summary

Small transformers trained on modular arithmetic fit their training set within a few hundred updates and generalise thousands of updates later. This study measures that delay as a time-to-event outcome over a preregistered grid, keeps every run, and treats runs that do not grok within 100,000 updates as censored. It then tests the weight norm and the Fourier concentration of the embedding as causal early-warning alarms for the coming generalisation. The Python package is `grokwatch` (project name **GrokWatch**).

## Method

| | |
|:--|:--|
| **Task** | Three arithmetic operations modulo 97, generated and hashed locally |
| **Grid** | Weight decay by training fraction by operation, five seeds per cell, 285 runs |
| **Outcome** | Updates from memorisation to generalisation, with runs that never grok censored at 100,000 |
| **Alarms** | Weight norm and Fourier concentration, evaluated causally with a false-positive bound of 20% |
| **Statistics** | Paired tests across seeds, Kaplan-Meier curves and censoring-aware survival analysis |
| **Compute** | 12.7 million updates, 18.4 hours of group training time on one RTX 5070 Ti Laptop GPU |
| **Software** | Python 3.14 with NumPy, SciPy, pandas, scikit-learn, matplotlib, PyYAML, pytest; exact versions in `requirements.txt` |

<p align="center"><img src="assets/trajectories.png" width="86%" alt="Training and test accuracy for five seeds per weight decay."></p>
<p align="center"><sub>Training and test accuracy for five seeds per weight decay.</sub></p>

## Result

The confirmatory session ran from 2026-11-21 (285 runs, five seeds per cell, session valid). Every number below is from `results/gpu-session-1/analysis.json`.

| Hypothesis | What was tested | Result | Verdict |
|:--|:--|:--|:--|
| H1 (primary) | Weight decay 1.0 shortens the delay from memorisation to generalisation against 0.1 | 15 of 15 pairs shorter, median 13,500 updates, p = 0.0003 | Supported |
| H2 | The weight norm falls before generalisation | 31 of 45 runs (69%), p = 0.008 on unmirrored pairs | Supported |
| H3 | A weight-norm or Fourier alarm warns of grokking with at most 20% false positives | false-positive rates 73%, 73% and 50% | Refuted |

- No run without weight decay groks; with decay, the step of grokking scales close to 1/(&eta;&lambda;) in every operation and fraction (exploratory).
- The Fourier concentration of the embedding rises in proportion to the coming delay; the norm alarm fires a few hundred updates after memorisation in nearly every run.
- A stopping rule on the training loss would have ended 80% of the runs that later grok.

<p align="center"><img src="assets/phase_diagram.png" width="86%" alt="Phase diagram of the grokking delay."></p>
<p align="center"><sub>Phase diagram of the grokking delay.</sub></p>

### Original preregistration

The hypotheses, decision rules, sample size and analysis were written down and hashed before the confirmatory run.
The text between `FROZEN:BEGIN` and `FROZEN:END` in `PREREGISTRATION.md` is hashed together with its configuration
file using SHA-256, with line endings normalised to LF:

| Files | SHA-256 |
|:--|:--|
| `PREREGISTRATION.md` + `config.yaml` | <code>ddbdf2478dbb96b59e30f2d5b565013ffd5882c74e78bd49d4fcb426beffa821</code> |

`python -m grokwatch.cli hash` (from `src/`) recomputes this digest. A full run refuses to start if either file has changed.

## Reproduce

The results were produced with Python 3.14 and the exact versions in `requirements.txt`. A CUDA GPU is strongly recommended: the 285 runs took 18.4 hours of group training time on one RTX 5070 Ti Laptop GPU (`--groups` splits the work across processes). The code runs on a CPU too, much more slowly.

```bash
git clone https://github.com/dspraneeth07/Grokking-Phase-Diagram-Early-Warning.git
cd Grokking-Phase-Diagram-Early-Warning
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Every block starts from the repository root. These steps need no GPU, no download and no new training: the analysis
is recomputed from the saved records in `results/` and matches the reported numbers exactly.

**1. Run the tests** <sub>(53 tests)</sub>

```bash
python -m pytest tests -q
```

**2. Check the preregistration hash** <sub>(must match the digest recorded in `metadata.yaml`)</sub>

```bash
cd src
python -m grokwatch.cli hash
```

**3. Generate the data and the splits** <sub>(writes the arithmetic tables and every split with their SHA-256 hashes; nothing is downloaded)</sub>

```bash
cd src
python -m grokwatch.cli audit
```

**4. Recompute the confirmatory analysis from the saved runs** <sub>(prints the verdict for each preregistered hypothesis)</sub>

```bash
cd src
python -m grokwatch.cli analyse --config ../config.yaml --out ../results/gpu-session-1
```

**5. Exploratory analyses**

```bash
cd src
python -m grokwatch.posthoc ../results/gpu-session-1
```

### Running the experiment again

A new run follows the same frozen protocol and decision rules, and refuses to start if the preregistration or its
configuration has changed.

**Smoke test (a few minutes on a laptop GPU, supports no claim)**

```bash
cd src
python -m grokwatch.cli run --config ../config.small.yaml --out ../results/smoke
python -m grokwatch.cli analyse --config ../config.small.yaml --out ../results/smoke
```

**Full session**

```bash
cd src
python -m grokwatch.cli run --config ../config.yaml --out ../results/my-session
python -m grokwatch.cli analyse --config ../config.yaml --out ../results/my-session
python -m grokwatch.cli figures --out ../results/my-session
python -m grokwatch.posthoc ../results/my-session
```

| Output | Reproducible? |
|:--|:--|
| Data tables and splits | Exactly: SHA-256 is recorded in `results/data_audit.json` and `results/splits.json` |
| Intervals and verdicts | Exactly, from the saved per-run results (fixed bootstrap seed) |
| Accuracies | Identical on the same hardware, library versions and thread count |
| Timings | Depend on the machine |

## Repository layout

```
Grokking-Phase-Diagram-Early-Warning/
├── src/                 # source code
│   └── grokwatch/       # experiment pipeline; `cli.py` is the entry point
├── tests/               # unit, numerical and end-to-end tests
├── results/             # every session: raw measurements, run records, analysis outputs and figures
├── assets/              # logo, photo and the figures shown in this README
├── PREREGISTRATION.md   # protocol; the FROZEN block was fixed before the confirmatory run
├── config.yaml          # preregistered configuration, hashed together with the frozen block
├── config.small.yaml    # small configuration for the smoke run
├── metadata.yaml        # recorded preregistration hashes and run provenance
├── requirements.txt     # exact package versions
├── CITATION.cff         # citation metadata
└── LICENSE              # Apache License 2.0
```

## Researcher

<table>
<tr>
<td width="168" align="center" valign="top">
<img src="assets/author.jpg" width="150" alt="Dhadi Sai Praneeth Reddy">
</td>
<td valign="top">

**Dhadi Sai Praneeth Reddy**<br>
B.Tech. student, Department of Computer Science and Engineering<br>
Vasavi College of Engineering, Hyderabad, India

Research on the measurement of general intelligence and its physical cost, energy-aware machine learning, agentic and multi-agent AI systems, cognitive security and sovereign language models. Every study is run under a preregistered protocol, and its code, raw measurements and analysis are released in full.

<a href="mailto:dspraneeth07@gmail.com">dspraneeth07@gmail.com</a> &nbsp;|&nbsp; <a href="https://orcid.org/0009-0002-1272-4666">ORCID 0009-0002-1272-4666</a> &nbsp;|&nbsp; <a href="https://dspraneeth07.in">dspraneeth07.in</a> &nbsp;|&nbsp; <a href="https://github.com/dspraneeth07">GitHub</a>

</td>
</tr>
</table>

## Citation

If you use this code or these results, please cite:

```bibtex
@misc{reddy2026grokking,
  author       = {Dhadi Sai Praneeth Reddy},
  title        = {When Does a Network Grok? A Preregistered Phase Diagram and Early-Warning Evaluation on Modular Arithmetic},
  year         = {2026},
  howpublished = {\url{https://github.com/dspraneeth07/Grokking-Phase-Diagram-Early-Warning}},
  note         = {Code, data and preregistration}
}
```

Machine-readable metadata is in `CITATION.cff`.

## License

Code: Apache License 2.0 (`LICENSE`). Documentation, figures and results: CC BY 4.0.
