Children's Handwriting Recognition (OCR)
What this file is. A working context document for Claude Code. It carries everything needed to research, plan, design, and build this project collaboratively with the two humans on the team. Drop it at the repository root so Claude Code loads it automatically at the start of every session. Keep it updated as decisions are made — it is the single source of truth for scope, conventions, and current state.

1. Project in one paragraph
We are building an offline Optical Character Recognition (OCR) system for children's handwriting — specifically the English handwriting of elementary-school-age children, which is far messier than adult handwriting: malformed letters, wildly inconsistent letter sizes, non-uniform spacing, reversed/mirrored letters, and lines that wander off the baseline. The system takes an image of a handwritten English word or sentence and returns the digital text. The core design is a hybrid pipeline: classical computer vision (OpenCV) does the geometric and photometric normalization (denoise, deskew, straighten lines, segment, normalize size), and a deep learning model does the actual image-to-text mapping. Success is measured with standard error metrics (CER and WER) against ground-truth transcriptions.

Fixed constraint: English only. All training data and all recognition targets are English (Latin script, left-to-right). No other language or script is in scope — this is settled, not a design decision to revisit.

Team: Guy Ratzin and Shon Simoni (two developers). Claude Code's role: collaborator and pair — propose approaches, explain the ML reasoning, write reviewable code, but treat scope and architecture choices as joint decisions (see §3).

2. Why this problem is genuinely hard (and why it's interesting)
Commercial OCR assumes relatively regular input. Children's handwriting breaks those assumptions:

High intra-class variance. The same letter looks radically different across children and even within one child's page. Feature extraction that works on stable adult script degrades sharply here.
Structural anomalies. Reversed letters (e.g. mirrored b/d), inconsistent baselines, letters that grow and shrink mid-word, and erratic spacing that makes word/character segmentation ambiguous.
Data scarcity as a design driver. Public handwriting datasets are overwhelmingly adult, and children-specific English data at word/line level is hard to come by. This is a genuine technical reality that shapes almost every design decision below (it pushes us toward augmentation, synthetic data, and adult→children transfer — see §6.5 and §7).
The upside: this is a real, underserved niche. Off-the-shelf OCR struggles with it, so a robust solution has genuine value (educational tools, early-writing assessment, digitization of classroom work).

3. How we work together (Claude Code, please read carefully)
This is a learning-and-research project for the team, not just a "ship it" task. The process matters as much as the artifact.

Baseline first, always. Before optimizing anything, get a thin end-to-end slice working: image in → preprocessing → model → decoded string out → CER computed, even on a tiny handful of samples, even if it just overfits one batch. A working skeleton de-risks the whole project and is worth more than a clever-but-incomplete component. Do this before we chase accuracy.
Propose, then confirm. For anything that sets direction — model family, adding a heavy dependency, changing the data strategy, big refactors — lay out the options with trade-offs and let the humans decide. Don't silently commit to an architecture.
Explain the ML reasoning. When you pick a loss, a layer, an augmentation, or a metric, say why in a sentence or two. The team is deliberately using tools that are new to them and wants to understand, not just run, the code.
Small, reviewable steps. Prefer incremental commits with clear messages over large dumps. One coherent change per commit.
Keep a decisions log. Record every non-obvious choice in docs/decisions.md (a lightweight ADR: context → decision → why → alternatives rejected). Update this CLAUDE.md's §5 status table as decisions land.
Verify assumptions before building on them. Especially the open questions in §5 and §12. If something is ambiguous, ask — a 30-second question beats a day of rework.
Reproducibility. Seed everything, log configs, version datasets. Every experiment should be re-runnable from a config file.
4. Goals and success criteria
Primary goal: convert children's English handwriting to digital text at high accuracy.

Concretely, the system must:

Ingest a real, "noisy," non-standard handwriting image and produce a text prediction.
Include a document-processing / preprocessing algorithm robust enough to prepare unpredictable input for the model.
Include a pattern-recognition model that maps normalized images to character/word sequences.
Handle the child-specific obstacles in §2 without the pipeline collapsing when writing leaves the line.
Report CER and WER on a held-out test set, plus a common-error analysis.
Measurable targets (to anchor in Session 1):

Metric	Definition	Starting target
CER (Character Error Rate)	Levenshtein edit distance at character level ÷ number of reference characters	Establish a baseline first; iterate down from there
WER (Word Error Rate)	Same, at word level	Report alongside CER; typically higher
We deliberately do not hard-code a "must beat X%" target yet — children's handwriting is hard and target realism depends on which dataset we land on. Set the target after the baseline tells us where we stand. (For calibration: strong transformer models reach roughly single-digit CER on clean adult English handwriting; children's messy input will be meaningfully harder.)

5. Key decisions to settle in Session 1
These gate everything downstream. Bring them to the humans early. Track status here as they're resolved. (Language is already fixed — English — so it is not among these.)

All five were settled on 2026-07-23 (full rationale in docs/decisions.md). Headline: major scope pivot — phase 1 is inference-only with a pretrained model, no training. The system must work immediately; fine-tuning on child-like data is deferred to phase 2.

#	Decision	Options / recommendation	Status
D1	Recognition granularity	(a) Isolated-character classification — simpler, and English character sets (EMNIST / NIST) are readily available; or (b) Word/line-level sequence recognition — matches the project vision (map image → string) and is very feasible in English via IAM. Recommendation: aim for (b) as the real target, optionally using a character-level (a) milestone as an early stepping stone.	☑ Decided: word/line-level sequence recognition (b). The pipeline segments pages into lines; the model reads whole lines.
D2	Deep-learning framework	PyTorch recommended (most HTR reference code and TrOCR live here). Keras/TF is acceptable, especially for the character-classification path. Pick one and commit.	☑ Decided: PyTorch (via Hugging Face transformers), MPS on Apple Silicon.
D3	Baseline model architecture	CRNN + CTC recommended as the baseline (see §6.2) — it is the "feature-extraction network + sequence-decoding network" combo described in the spec, trains from scratch on modest data, and iterates fast. TrOCR fine-tuning is the ambitious stretch (see §6.3).	☑ Decided (pivot): microsoft/trocr-base-handwritten, fine-tuned on real uploaded children's pictures (childtune-v2). CRNN-from-scratch dropped; trocr-large removed from the project (2026-07-23).
D4	Data strategy	Which English datasets, how much synthetic generation, and whether to warm-start on adult data (IAM) and fine-tune on children's data — a known win (see §7).	☑ Decided: no training data needed in phase 1. Evaluation via own labeled photos (scripts/evaluate.py) + rendered sanity samples (scripts/make_test_samples.py).
D5	Compute	Local GPU? Cloud (Colab/Kaggle free tiers, or a paid instance)? Training HTR models needs a GPU for reasonable iteration speed.	☑ Decided: local Apple Silicon Mac (MPS/CPU), inference-only. GPU (e.g. Colab) only needed if phase-2 fine-tuning happens.
6. Recommended technical approach
This section is a starting proposal, not a mandate. Refine with the humans.

6.1 Overall pipeline (hybrid CV + DL)
image ──► [1] Preprocessing (OpenCV)  ──► [2] Deep model  ──► [3] Decoding ──► "text"
                 │                              │                    │
         denoise, deskew,               CNN features +        CTC / autoregressive
         line straightening,            sequence model        decode + optional
         segmentation,                                        language-model rescoring
         size normalization
                                              │
                                        [4] Evaluation: CER / WER + error analysis
The hybrid split is a deliberate design choice: offloading geometric normalization to classical CV reduces the learning burden on the model and shortens training — the model doesn't have to learn to be invariant to skew/scale from scratch. Keep the preprocessing/recognition boundary clean so either half can be upgraded or swapped without breaking the pipeline.

6.2 The model — CRNN + CTC (recommended baseline)
The dominant, well-understood paradigm for reading a text image without needing per-character segmentation:

CNN backbone extracts a feature map from a height-normalized line/word image. Start simple (a few conv+pool blocks); optionally graduate to a light ResNet/EfficientNet-style extractor.
Sequence-ify: slice the feature map into a left-to-right sequence of frames along the width axis.
Recurrent layers (BiLSTM) model context across frames and emit per-frame character probabilities.
CTC loss during training aligns the frame-level predictions to the target string without needing to know where each character sits — it marginalizes over all valid alignments (using a special "blank" symbol). This is exactly what makes segmentation-free HTR work, and why we can avoid brittle per-letter cutting.
Decoding at inference: greedy CTC decode to start; add beam search (and optionally a character/word language model) later to squeeze out errors.
Why this baseline: it matches the architecture the team already sketched (feature extraction → sequence decoding), it trains from scratch on the modest data we'll have, and it iterates fast on a single GPU.

6.3 Stretch model — TrOCR (transformer)
If the baseline works and we want higher accuracy: TrOCR pairs a Vision-Transformer image encoder with a Transformer text decoder and reaches state-of-the-art accuracy on adult English handwriting. Because our task is English, its pretrained checkpoints are a straightforward asset — we can fine-tune the released handwritten checkpoint (e.g. microsoft/trocr-base-handwritten, via Hugging Face transformers) directly on our data, which is attractive precisely because our labeled children's data is scarce. Caveat: Transformers are heavier (more memory, slower) than CRNN, so treat TrOCR as a phase-2 experiment after the baseline works — not the starting point.

6.4 Preprocessing stage (OpenCV) — what to build
Roughly in order, each as a small, independently testable function:

Grayscale + denoise — Gaussian/median/bilateral filtering or non-local means to suppress paper texture and scan noise.
Binarization (optional) — Otsu or adaptive/Sauvola thresholding. Note: deep models sometimes do better on grayscale than hard-binarized input; make this a toggle and compare.
Deskew — estimate skew (projection profiles, Hough lines, or minAreaRect on text pixels) and rotate to level.
Baseline / slant handling — straighten wandering lines and normalize slant; this is where child-specific "off the line" writing gets tamed.
Segmentation — split page → lines → words (projection profiles, connected components, or contour analysis). Keep segmentation as loose as the granularity decision (D1) allows; CTC removes the need for character-level cuts.
Size normalization — resize to a fixed height (e.g. 32 or 64 px) preserving aspect ratio, then pad width to a batch-consistent size.
6.5 Data augmentation — critical given scarcity
With little real children's data, augmentation and synthesis do heavy lifting:

Geometric: rotation, shear/slant, scaling, translation, and especially elastic distortions (very effective for handwriting).
Photometric: brightness/contrast jitter, blur, additive noise, simulated ink/paper artifacts.
Child-trait simulation: stroke-width variation (morphological dilate/erode), baseline waviness, inter-character spacing jitter — deliberately manufacture the "messiness" the model must survive.
Synthetic text rendering: render English strings in handwriting-style fonts and distort them to bootstrap volume and cover rare characters.
Transfer strategy: research on children's handwriting consistently finds that warm-starting on / mixing in adult data and then fine-tuning on children's data improves children's recognition — plan the training curriculum around this (adult English → children's English).
Suggested libraries: albumentations or imgaug for image augmentation.

6.6 Evaluation — how we know it works
CER and WER as defined in §4 (use jiwer, torchmetrics, or a small Levenshtein routine — don't hand-roll edit distance from scratch unless as a learning exercise).
Error analysis: per-character confusion, worst-performing samples, failure-mode buckets (reversed letters? tight spacing? faint strokes?). This directly feeds the fine-tuning phase.
A properly held-out children's test set that never touches training — guard against leakage from augmentation (don't let augmented copies of a test image sneak into train).
7. Datasets (research summary — verify licenses before use)
The practical reality: children-specific English handwriting at word/line level is scarce. The richest English handwriting corpora are adult, and most children-specific handwriting datasets that exist are non-English character sets. This gap drives the data strategy in §6.5 / D4.

English handwriting to build on:

IAM Handwriting Database — the English gold standard, ~13k text lines from ~657 writers; still the most-cited HTR benchmark. Ideal for standing up the end-to-end pipeline and as an adult pre-training base to fine-tune from.
GNHK (GoodNotes Handwriting Kollection) — unconstrained, real-world English handwritten notes; closer to messy production data than lab-clean IAM.
EMNIST / NIST Special Database 19 (and the derived Kaggle A–Z set) — handwritten English letters and digits. Not children-specific, but the natural choice for a character-level classification baseline (D1, option a).
Strategy given the scarcity of children's English data:

Stand the pipeline up on IAM first — it "just works," is well-documented, and proves the end-to-end slice.
Lean heavily on augmentation (§6.5) and synthetic text rendering to manufacture both volume and child-like messiness.
Use an adult→children curriculum: warm-start on adult English (IAM), then fine-tune on whatever children's English samples we can gather. The children's-handwriting literature consistently reports that including adult data measurably improves recognition of children's writing.
Getting real children's data: whether we can collect our own English children's samples (a classroom source, our own scanning) is an open question (§12). If we can't, we're dependent on synthesis + augmentation layered on top of adult data.

Always confirm license terms (some sets are research-only or require registration) and record provenance in docs/decisions.md.

8. Proposed repository structure
The layout below keeps the preprocessing/recognition boundary explicit, so either half can be upgraded independently.

handwriting-ocr/
├── CLAUDE.md                    # this document (repo root → auto-loaded)
├── README.md                    # human-facing quickstart
├── requirements.txt             # or pyproject.toml
├── .gitignore                   # ignore data/, experiments/, checkpoints
├── config/                      # YAML configs, one per experiment (fully reproducible)
├── data/
│   ├── raw/                     # downloaded datasets (gitignored)
│   ├── processed/               # after preprocessing (gitignored)
│   └── synthetic/               # generated samples (gitignored)
├── src/
│   ├── preprocessing/           # OpenCV pipeline (denoise, deskew, segment, normalize)
│   ├── data/                    # Dataset classes, dataloaders, augmentation, label encoding
│   ├── models/                  # crnn.py, trocr_wrapper.py, backbones
│   ├── training/                # train loop, CTC setup, schedulers, checkpointing
│   ├── evaluation/              # CER/WER, decoding (greedy/beam), error analysis
│   └── utils/                   # seeding, logging, config loading, viz
├── scripts/                     # CLI entrypoints: download_data, preprocess, train, evaluate, predict
├── notebooks/                   # exploration & visualization (not the source of truth)
├── experiments/                 # run logs, checkpoints, metrics (gitignored)
├── tests/                       # unit tests, esp. for preprocessing + metrics
└── docs/
    ├── decisions.md             # running ADR / decisions log
    └── progress.md              # build status & notes
9. Environment & stack
Python 3.10+
DL framework: PyTorch (+ torchvision) — or TensorFlow/Keras (pick per D2)
Classical CV: opencv-python
Numerics/data: numpy, pandas
Augmentation: albumentations (or imgaug)
Metrics: jiwer / torchmetrics / editdistance
Transformers (stretch/TrOCR): Hugging Face transformers + datasets
Experiment tracking: TensorBoard or Weights & Biases
Utilities: tqdm, matplotlib
Compute: a CUDA GPU is strongly recommended for training. If no local GPU, Google Colab or Kaggle Notebooks give free GPU time; document whichever we pick (D5).
Set up a virtual environment early, pin versions in requirements.txt, and seed all RNGs (random, numpy, framework) for reproducibility.

10. Suggested build order
This is the natural dependency order — each stage builds on the previous. It is intentionally not a schedule; the team owns any timeline. Track per-stage status and notes in docs/progress.md.

Research & setup — settle D1–D5; scaffold the repo (§8); stand up a reproducible environment (§9); locate and sample-download the English data (§7); skim the references (§13).
Preprocessing — build the OpenCV pipeline (denoise → deskew → line-straighten → segment → normalize) as small, tested functions, plus the augmentation module (§6.4–6.5).
Model — implement CRNN+CTC (§6.2); label encode/decode; get a thin end-to-end slice running (overfit a tiny batch to prove the pipeline works before scaling).
Training — full training loop with checkpointing and logging; hyperparameter tuning; the adult→children curriculum if chosen (§6.5).
Evaluation & optimization — CER/WER on the held-out test set; greedy→beam decoding; error analysis; targeted fine-tuning against common failure modes (§6.6).
Wrap-up — edge-case testing on barely-legible input; finalize documentation (written throughout, not at the end); produce the summary report and/or demo.
11. Coding conventions & practices
Style: follow PEP 8; use type hints; keep functions small and single-purpose (especially preprocessing steps, so they're unit-testable).
Config over hard-coding: experiment parameters live in config/*.yaml, not scattered in code. Every training run reproducible from its config + seed.
Tests: unit-test preprocessing transforms and the CER/WER implementation — these are correctness-critical and easy to get subtly wrong.
Commits: small and descriptive; one coherent change each.
Logging: log configs, metrics, and sample predictions per run to experiments/.
Don't reinvent: use established implementations for edit distance, CTC, and standard layers; save from-scratch reimplementation for when it's a deliberate learning goal.
Reproducibility: seed all RNGs; pin dependency versions; version/record which dataset snapshot each run used.
12. Open questions for the humans
Claude Code — surface these early and don't guess:

D1 — Word/sentence-level recognition, or start with isolated characters?
Do we have access to any real English children's handwriting samples of our own (school partnership, collected/scanned images), or are we fully dependent on public datasets + synthesis?
D5 — What compute is available (local GPU, Colab/Kaggle, paid cloud)?
Is the deliverable a research report, a live demo, or both? (Affects how much we invest in an inference/CLI/UI wrapper.)
Any hard constraints — submission deadline, required libraries/frameworks mandated by the course, must-run-on-a-specific-machine?
13. References & further reading
(Verify and read during the research phase; confirm dataset licenses before use.)

Architectures

TrOCR: Transformer-based OCR with Pre-trained Models — https://arxiv.org/abs/2109.10282
CRNN (Shi, Bai & Yao, 2016), the segmentation-free HTR foundation; reference PyTorch implementation — https://github.com/meijieru/crnn.pytorch
HTR-VT: Handwritten Text Recognition with Vision Transformer — https://arxiv.org/pdf/2409.08573
Children's handwriting (cited for methodology — the adult→child transfer finding and difficulty characterization — not as English data sources)

Deep Learning-Based Child Handwritten Character Recognition (adult-data-transfer finding) — https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10422599/
Dhad — A Children's Handwritten Characters Dataset — https://www.mdpi.com/2076-3417/14/6/2332
Deep Learning-Based Potential Dysgraphia Detection and OCR (children's handwriting OCR pipeline) — https://arxiv.org/abs/2411.13595
English datasets & tutorials

Survey of open handwriting/OCR datasets (IAM, GNHK, EMNIST, etc.) — https://www.shaip.com/blog/15-best-opensource-handwriting-dataset/
OpenCV + Keras/TensorFlow handwriting OCR tutorial (practical preprocessing + character model) — https://pyimagesearch.com/2020/08/24/ocr-handwriting-recognition-with-opencv-keras-and-tensorflow/
Suggested first session
Walk the humans through §5 and settle D1–D5 (at minimum D1 granularity and D2 framework).
Scaffold the repo per §8; set up the environment per §9; commit.
Locate and sample-download the English dataset implied by D1 (IAM for word/line-level; EMNIST/NIST for a character baseline); log licenses.
Stand up the thinnest possible end-to-end slice (§3.1) on a few samples — prove image → preprocess → model → decode → CER before anything else.
Update this file's §5 status table and open docs/decisions.md + docs/progress.md.
