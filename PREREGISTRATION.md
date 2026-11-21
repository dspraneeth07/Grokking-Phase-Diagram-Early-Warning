# Preregistration: ADV-003 GrokWatch

| | |
|---|---|
| State | Frozen |
| Frozen at | 2026-11-21 |
| sha256 | recorded in `metadata.yaml` (`preregistration.sha256`) |

The text between the FROZEN markers, together with `config.yaml`, is hashed. After freezing this block is never edited;
any change is reported as a deviation in RESULTS.md and in the paper.

What was seen before freezing: the literature (LITERATURE_AUDIT.md) and implementation smoke runs of single seeds at
training fraction 0.5 (transformer: addition with weight decay 0 and 1, multiplication with weight decay 1, minibatch
addition; MLP: addition and subtraction), at most 3,000 updates each. They were used to check the code, to measure
speed, and they revealed the mirrored-pair effect described under H2. No run of the preregistered grid was made.

<!-- FROZEN:BEGIN -->
## Research questions

RQ1. How do AdamW weight decay and training-set fraction change whether, and when, a small transformer trained on
modular arithmetic (p = 97) generalises after memorising?
RQ2. Do these effects depend on the operation (+, -, x), the initialisation scale, the batch regime, the learning rate
or the weight-decay parameter policy?
RQ3. Does the weight norm, or the Fourier concentration of the embedding, signal grokking before it happens, with useful
lead time and few false alarms?

## Task and data

All p^2 = 9,409 operand pairs (a, b), a, b in {0..96}, generated in code; target c = (a o b) mod 97 for one operation per
run. Input tokens [a, b, =] (operands 0..96, '=' is 97); the model predicts c at the '=' position. For each seed index
s in {0..4} the split seed is 1000 + s: a seeded random permutation of the 9,409 pairs, the first round(f x 9409) pairs
train, the rest test. Splits depend only on (f, split seed); they are shared across operations, weight decays and
initialisation scales, so those comparisons are paired. There is no validation set; nothing is tuned; every
hyperparameter is fixed in config.yaml. The test split is never used for training, selection or early stopping; its one
use in training is the post-grokking termination below.

## Models and optimisation

Transformer (Nanda et al., 2023): 1 layer, d_model 128, 4 heads, d_mlp 512, ReLU, learned token and positional
embeddings, no LayerNorm, untied unembedding, no biases except in the MLP; 222,592 parameters. Initialisation: Gaussian,
std 1/sqrt(128) for all weights except the unembedding (1/sqrt(97)), zero biases, every initial tensor multiplied by the
initialisation scale (1 unless stated). Initialisation seed = s.
MLP control: one-hot(a) and one-hot(b) concatenated (194 inputs), two ReLU layers of width 256, linear output to 97
classes; PyTorch default initialisation.
Optimiser: AdamW (decoupled weight decay), lr 1e-3, betas (0.9, 0.98), eps 1e-8, linear warm-up over 10 updates then
constant, no gradient clipping. Primary decay policy: all parameters decay (as in both reference implementations).
Full-batch training unless stated. Strict FP32 (TF32 off), deterministic kernels.
Budget: 100,000 updates. Metrics every 100 updates on all 9,409 pairs. A run that has reached sustained grokking stops
10,000 updates after its sustained-grokking step (to save compute); every other run trains for the full budget.

## Grid (config.yaml)

B_primary: transformer, addition, f in {0.3, 0.5, 0.7}, weight decay in {0, 0.1, 0.3, 1.0}, 5 seeds (60 runs; weight
decay 0 is the no-decay baseline; addition, f = 0.3, weight decay 1.0 is the reference cell).
C_operations: subtraction and multiplication, f in {0.3, 0.5, 0.7}, weight decay in {0.1, 0.3, 1.0}, 5 seeds (90).
D_init: addition, f = 0.3, weight decay in {0.1, 0.3, 1.0}, initialisation scale in {0.5, 2}, 5 seeds (30); scale 1
comes from B.
E_minibatch: as D with scale 1, minibatch 512 (each run its own without-replacement epochs) (15).
F_lr: as E but full batch and lr 3e-4 (15).
G_policy: as F but lr 1e-3 and token/positional embeddings and biases excluded from decay (15).
H_mlp: MLP, addition, f in {0.3, 0.5, 0.7}, weight decay in {0, 0.1, 0.3, 1.0}, 5 seeds (60).
Execution order is the order above. If the session cannot finish, completed groups are reported and the rest are listed
as not run.

## Definitions

t_train99: first evaluated step with train accuracy >= 0.99. t_test99: first step with test accuracy >= 0.99 (may be
transient). t_grok (sustained grokking): first step t with test accuracy >= 0.99 at t and at the next 9 evaluations.
Delay D = t_grok - t_train99. A run without t_grok is right-censored at its last evaluated step and has no delay; a
crossing whose 10-evaluation window is cut off by the budget is censored. Unmirrored test pairs: test pairs (a, b) whose
mirror (b, a) is not a training pair; t_test50_um: first step with accuracy >= 0.5 on them. Weight norm: l2 norm of all
parameters. Trailing slope at step t: least-squares slope of the norm over evaluations in [t - 500, t]. Norm-decline
onset: first evaluation t >= t_train99 starting 3 consecutive evaluations with negative trailing slope. Fourier
concentration S5: share of the embedding's non-constant Fourier energy in its 5 largest folded frequencies, the DFT taken
over Z_97 in token order for + and -, and over (Z_97)^* in discrete-log order (generator 5) for x.

## Hypotheses and decision rules

**H1 (weight decay shortens the delay).** In B_primary, pair each (f, s) at weight decay 1.0 with the same (f, s) at
0.1 (15 pairs). For each run, delay-scale time is t_grok - t_train99 if it grokked, else (last step - t_train99), a lower
bound. Pairs where both runs are censored are dropped. Let d = time(0.1) - time(1.0).
Supported: one-sided Wilcoxon signed-rank test of d > 0 gives p < 0.05, and at least as many runs grok at 1.0 as at 0.1.
Refuted: the median of d is <= 0, or fewer runs grok at 1.0 than at 0.1. Otherwise inconclusive.

**H2 (the norm falls before generalisation).** Among B_primary runs with weight decay > 0 that grok, the norm-decline
onset precedes t_test50_um (generalisation onset on unmirrored pairs; for commutative operations the full test accuracy
passes 50% by memorising mirrored pairs, so the raw threshold does not mark generalisation). Runs with no onset, or with
onset at or after t_test50_um, count against H2. Supported: the onset precedes in more than half of the eligible runs
and a one-sided binomial test against 0.5 gives p < 0.05. Refuted: it precedes in half or fewer. Otherwise
inconclusive. The same analysis with raw test accuracy (t_test50) is reported alongside.

**H3 (early warning is useful).** Evaluation set: B_primary and C_operations (150 runs). Indicators, armed at t_train99
and computed only from training accuracy and weights up to the current evaluation (never test accuracy):
saturation (fires at t_train99; a reference alarm); norm (fires at the 3rd consecutive evaluation with negative
trailing slope); fourier (fires at the 3rd consecutive evaluation with S5 at least 0.10 above its value at t_train99);
combined (fires when both norm and fourier have fired). In a grokking run, firing before t_grok is a true positive with
lead t_grok - t_fire and normalised lead lead / D; firing at or after t_grok, or never, is a false negative. In a
censored run, firing at any step is a false positive; otherwise a true negative.
An indicator is useful if its median normalised lead among true positives is >= 0.10 and its false-positive rate is
<= 0.20. If the evaluation set has no censored run the false-positive rate cannot be estimated and usefulness is not
demonstrated. H3 is supported if the norm, fourier or combined indicator is useful; refuted if none is useful and each
has median normalised lead <= 0 or false-positive rate > 0.30; otherwise inconclusive.

## Secondary and exploratory analyses (reported, not confirmatory)

Grokking probability per cell with Wilson 95% intervals; Kaplan-Meier time to sustained grokking per cell (median, with
censoring), log-rank tests across weight decays within each (operation, f), Holm-corrected within the family;
Spearman correlation of weight decay with delay-scale time (censored at the bound), each run one observation; effect of
f on grokking probability; operation, initialisation scale, minibatch, learning rate and decay policy compared with the
matching primary cells; MLP control; layer-wise norms; Fourier entropy and unembedding concentration; train-loss early
stopping baseline: stop at the first evaluation after which the train loss has not improved by at least 1% relative to
its running minimum for 500 updates, and report how often that stop precedes t_grok and the test accuracy there.
Repeated evaluations within a run are never treated as independent observations.

## Failure criteria

The pipeline is considered invalid (and the hypotheses are not tested) if the reference cell (addition, f = 0.3, weight
decay 1.0) shows sustained grokking in fewer than 3 of 5 seeds, or if any run in B_primary fails to reach 99% train
accuracy within the budget at weight decay 0.

## Exclusions

No run is dropped after its outcome is seen. Failed and censored runs are kept and reported with full logs. Seeds,
grid and thresholds are those above and in config.yaml.
<!-- FROZEN:END -->
