# rnareact

Can measured chemical reactivity predict RNA tertiary geometry well enough, and
transferably enough, to condition a structure model on it?

**On the data that exists, no.** This repository builds the joined dataset that
the question needs, and then shows that an apparently strong result on it is
homology leakage.

## Result

Joining the PDB to the RNA Mapping Database gives 247 structures with both a
solved structure and per-nucleotide reactivity. Fitting reactivity to the
inter-atomic distances Deenalattha et al. regressed, with folds drawn over
cd-hit sequence families at 95% identity, reaches R^2 = 0.72 on the P-P panel.

That number is leakage. Held-out families scored up to 0.994, which does not
happen to a molecule the model has not seen -- and it had seen them: eight of
those "families" are the same group I intron, sharing up to 89% of their
residue pairs and agreeing on distance to a median of 0.06-0.22 A. Merging
families by shared structural content takes 59 families to 9 distinct
molecules, and the same fit to R^2 = 0.005.

Two further findings bound the question rather than the method:

* **A sequence-motif lookup table predicts the distance better than any
  reactivity model here.** Predicting a held-out pair from the other pairs
  sharing its 3-mer context on both strands gives R^2 = 0.81 for P-P at an MAE
  of 0.63 A, against a distance SD of 3.24 A. (The raw within-motif variance
  share is 91%, but that counts a motif seen once as perfectly explained; 53 of
  145 motifs hold a single pair, so the cross-validated figure is the one to
  quote.) Reactivity scored at or below zero on the same folds.
* **Motifs do not transfer.** 117 of 145 occur in exactly one molecule, so
  there is almost nothing for a within-motif relationship to generalise to.

None of this contradicts Deenalattha et al., who fitted *within* motifs on one
protocol and reported in-sample R^2. It refutes the stronger claim this project
needed, and the binding constraint is the intersection of the two archives --
9 molecules -- not any modelling choice.

## Result 2: the split itself leaks, and the model has no non-canonical ability without it

The first result bounds the reactivity question. This one is about the
benchmark, it needed no reactivity data, and it replicates across two
architectures.

Training the pair and distance heads on RhoFold+'s trunk over 533 structures
(766 in the train part, less 233 above `--max-len 256`) and scoring the
held-out part gives non-canonical F1 = 0.070 and a median INF-nwc of 0.000.
Stratifying those 409 held-out structures by their maximum BLAST identity to
any training structure shows where the 0.070 comes from:

| identity to training | structures | C1'-C1' R^2 | INF-nwc | non-canonical F1 |
|---|---|---|---|---|
| <30%   | 202 | 0.353 | 0.000 | 0.026 |
| 30-50% | 110 | 0.227 | 0.000 | 0.094 |
| 50-60% |  42 | 0.464 | 0.000 | 0.096 |
| 60-70% |   9 | 0.309 | 0.000 | 0.069 |
| 70-80% |  18 | 0.243 | 0.000 | 0.082 |
| 80-90% |  28 | 0.684 | 0.283 | 0.379 |

The 80-90% band is the only bin with any non-canonical capability at all. It
holds 157 of 2,978 reference pairs (5.3%) and supplies 55 of 182 hits (30%),
and four crystal forms of one 161-nt molecule give 38 of those 55.

**The first split was worse.** Built the way the field builds them -- cd-hit-est
at 90% identity -- it left 90 of 414 held-out structures (22%) with a BLAST
match at 90% or above, and those carried 251 of 313 hits: four fifths of the
measured performance from a fifth of the reference pairs. 84 of the 148 offending
chains matched a training chain of the *same length* with every base identical.
Three over-crystallised oligos, the bacterial 16S A-site construct among them,
absorbed 81 of them.

Rebuilding on query-coverage identity (`scripts/cluster_blast.py`) leaves 0 of
667 test chains at or above 90%, worst case 0.8816. It also collapses the
dataset: 979 chain families under cd-hit at 90% become 561 under BLAST, and 779
structure families become 514. The standard control overstates this dataset's
independent diversity by 74%.

**Replication.** Swapping RNA-FM for RiNALMo-giga (650M parameters, frozen)
gives F1 0.044, `<30%` F1 0.017, and INF-nwc 0.000 in every bin below 80% --
the same floor, and again the 80-90% band is the only nonzero one. Note that
arm E is *not* a clean RiNALMo-vs-RNA-FM comparison: resizing
`rna_fm_reduction` from Linear(896, 256) to Linear(1408, 256) means that layer
cannot inherit pretrained weights, and it is zero-initialised (see
`rnareact/model/language_model.py`), so arm E also starts with no language-model
contribution and learns the projection from scratch. Default-initialising it
instead put random values into a pretrained trunk: chance-level loss, gradient
norms at 1e12, non-finite by step 20.

**Not zero, just useless.** At `<30%` identity the model lands 38 hits against
2.4 expected by chance given the same prediction counts and candidate pairs --
15.9x enrichment, about 23 Poisson sigma. There is real non-canonical signal on
unrelated RNAs; F1 0.026 is what it is worth.

Reproduce with:

    python scripts/cluster_blast.py --sequences data/chain_sequences.parquet \
        --threshold 0.9 --out data/structure_clusters_blast.parquet
    python -m rnareact.data.split_orphan --clusters data/structure_clusters_blast.parquet \
        --threshold 0.9 --mode grouped --out data/splits_blast.parquet
    python -m rnareact.train.entry --arm a_baseline \
        --chains data/chain_sequences.parquet --pairs data/pairs_curated.parquet \
        --splits data/splits_blast.parquet --epochs 30 --max-len 256 --out runs/blast
    python -m rnareact.eval.run_eval --checkpoint runs/blast/.../ck_15990.pt \
        --chains data/chain_sequences.parquet --pairs data/pairs_curated.parquet \
        --splits data/splits_blast.parquet --part test --max-len 256 \
        --out results/eval_blast.json
    python -m rnareact.eval.identity_curve \
        --chains data/chain_sequences.parquet --splits data/splits_blast.parquet \
        --eval results/eval_blast.json --out results/identity_curve_blast

`--splits` is not optional for `run_eval`: without it the holdout is a hash
slice of every structure, which overlaps a structural training set and scores
trained-on structures as held out.

## Reproducing it

    bash env/setup.sh                                     # conda environment
    bash scripts/phase1_structures.sh                     # PDB -> annotated pairs
    python -m rnareact.data.fetch_rmdb catalogue
    python -m rnareact.data.fetch_rmdb fetch --one-dimensional --max-constructs 50
    python -m rnareact.data.fetch_rmdb ingest             # RMDB -> reactivity
    python -m rnareact.data.join_benchmark sequences
    python -m rnareact.data.join_benchmark match          # the join
    python -m rnareact.data.build_training_table --deenalattha-only
    python scripts/run_distance_analysis.py               # the finding, and the figure

`run_distance_analysis.py` is self-contained given the regression table and the
structures: it validates that the sequence context is in the same residue
frame as the pair table, aggregates repeated traces, detects and merges
same-molecule families, fits with matched shuffled controls, and writes the
figure.

The frame check is not a formality and it **aborts** rather than warning. The
fetcher writes `1ehz.cif` while the pair table says `1EHZ`, so on a
case-sensitive filesystem a naive lookup misses every structure -- and misses
silently: the residue map comes back empty, every context becomes `...`, and
the variance decomposition prints 0.0% in a table that otherwise looks
finished. Lookup is now case-insensitive, and a run whose context disagrees
with the pair table's own bases stops instead of reporting numbers.

`pytest tests` covers every correctness bug found while building this: the
Leontis-Westhof key mismatch, per-chain duplex detection, the tab-delimited
RDAT format and its two dialects, buffer-as-probe, `WWc` demotion, reactivity
frame-shift, and the leakage detection itself.

---

# rnareact

Reactivity-conditioned RNA 3D structure prediction.

**The question.** Chemical probing reactivity is used everywhere to decide
*which* nucleotides pair. Deenalattha et al. 2026 showed it also encodes *how*
they pair, correlating with interatomic distances across non-canonical pairs
(R² = 0.51–0.64) and rescuing geometries that unconstrained sampling cannot
find. That geometric channel has only ever been exploited by hand — a fitted
regression into a Rosetta constraint, a reactivity-keyed lookup table into
OpenMM, reactivity-weighted pairing in SimRNA. This repo tests whether
**learning** the reactivity-to-geometry map inside a differentiable 3D
predictor beats **tabulating** it outside one.

**Primary endpoint:** INF-nwc, interaction network fidelity over non-Watson-Crick
base pairs, on structurally dissimilar orphan RNAs. Bahai et al. 2024 report a
median at or near zero for every deep-learning method there, so it is the
metric with headroom.

## Status

| Component | State |
|---|---|
| `rnareact/eval/metrics.py` | done, 26 unit tests |
| `rnareact/structure.py` | done, validated on PDB 1EHZ (21/21 cloverleaf, 9/9 tertiary pairs) |
| `rnareact/data/rdat.py` | done, 9 unit tests |
| `rnareact/data/fetch_pdb_rna.py` | written, `download` path exercised; `search` needs a run on your box |
| `rnareact/data/annotate_pairs.py` | done; run end-to-end on 6 structures (317 pairs, 49 regressable mismatches) |
| `rnareact/data/cif_to_pdb.py` | done; mmCIF->PDB for barnaba, round-trip verified on 6 structures |
| `rnareact/data/normalize.py` | done, 8 unit tests |
| `rnareact/data/fetch_rmdb.py` | `ingest` done; `fetch` needs its endpoint confirmed on your box |
| `scripts/doctor.py` | checks the env is internally consistent before a long run |
| `rnareact/model/` | not yet written |

55 tests pass. Nothing in `model/` or `train/` exists yet; that comes after the
benchmark is built, because the dataset size decides the architecture budget.

## Setup

On the A100 box (Linux, CUDA 12.x), from WSL:

Work on the Linux filesystem, not under `/mnt/c`: WSL's I/O across that
boundary is roughly 10-20x slower, which matters once you are writing a few
thousand mmCIF files. `setup.sh` warns if the repo is in the wrong place.

```bash
unzip ~/rnareact.zip -d ~ && cd ~/rnareact

# miniforge, if conda is not already there
wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash Miniforge3-Linux-x86_64.sh -b -p "$HOME/miniforge3"
"$HOME/miniforge3/bin/conda" init bash && exec bash   # persists across shells

bash env/setup.sh                 # CPU only, ~2 GB; ends by running the tests
```

`setup.sh` fetches the test structure, runs `scripts/doctor.py` and runs the
suite itself, then exits non-zero if anything failed. Expect `55 passed` and
`setup done and verified`. Verified against Python 3.11.18, numpy 1.26.4 and
biotite 1.6.0.

If an environment ever goes wrong mid-project, rebuild rather than unpick it:

```bash
conda deactivate && conda env remove -n rnareact -y
bash env/setup.sh
```

Plain `setup.sh` installs the data pipeline and builds USalign, which the
orphan split needs. `biotite` is pinned to 1.6.0, the last release supporting
Python 3.11; 2.x needs 3.12+ and pip will refuse it. `barnaba` is installed as
a separate step so a failure there cannot abort the environment. `setup.sh --gpu` adds torch, clones RhoFold+ and RiNALMo,
and downloads the RiNALMo weights (2.6 GB from Zenodo record 15043668) -- only
needed from the training steps on.

## Build the structure side of the benchmark

```bash
python -m rnareact.data.fetch_pdb_rna search   --out data/pdb_rna_ids.txt
python -m rnareact.data.fetch_pdb_rna download --ids data/pdb_rna_ids.txt \
                                               --out data/structures
python -m rnareact.data.annotate_pairs --structures data/structures \
                                       --out data/pairs.parquet --annotator dssr
```

`search` filters to entries with RNA and no protein or DNA, 15–1000 nucleotides.
Expect roughly 1,200 pure RNA entries before curation — Melfi et al. used about
a tenth of that after filtering, which is the honest expectation for how much
supervised 3D data exists.

`annotate_pairs` needs an external annotator for Leontis-Westhof families.
DSSR is the reference implementation; Barnaba (`pip install barnaba`, already in
the env) is the open alternative. The `builtin` annotator finds the interaction
network but not the families, so it cannot support INF-nwc — the CLI refuses to
write an untyped table unless you force it.

## What is deliberately not here

A `search.rcsb.org` query, a HuggingFace download and a Kaggle pull cannot run
from the Claude container, so those paths are written but unexercised. Run them
first and report what comes back before anything depends on their output.

## Layout

```
env/                 conda environment and setup script
rnareact/
  structure.py       mmCIF/PDB parsing, base-pair detection, pair geometry
  eval/metrics.py    INF, INF-nwc, lDDT, LW recovery, TM-score
  data/
    fetch_pdb_rna.py RCSB search and mmCIF download
    annotate_pairs.py per-pair table with LW family and geometry
    rdat.py          RMDB chemical-mapping format reader
    normalize.py     boxplot and 2-8% reactivity normalisation
    fetch_rmdb.py    RDAT download and ingest to a normalised table
scripts/             test-data fetch, environment doctor, phase-1 runbook
tests/               47 tests, all with hand-computed or literature expectations
third_party/         RhoFold+, RiNALMo, rna3db, USalign (created by setup.sh)
weights/             model checkpoints (created by setup.sh)
```

## Key references

- Kretsch et al. 2025, CASP16 nucleic acid assessment — doi:10.1002/prot.70072
- Deenalattha et al. 2026, DMS reactivity and 3D features — doi:10.1093/nar/gkag672
- Bahai et al. 2024, orphan-RNA benchmarking — doi:10.1371/journal.pcbi.1012715
- Shen et al. 2024, RhoFold+ — doi:10.1038/s41592-024-02487-0
- Penić et al. 2025, RiNALMo — doi:10.1038/s41467-025-60872-5
- Calonaci et al. 2020, learned reactivity-to-pseudo-energy — doi:10.1093/nargab/lqaa090
- Peng et al. 2025, independent AF3 benchmark — doi:10.1093/bib/bbaf616


## Why the barnaba path converts to PDB

mdtraj 1.9.9 cannot parse mmCIF. It delegates to OpenMM's PDBx reader, so
`import barnaba` succeeds while every `md.load()` of a `.cif` raises
`ModuleNotFoundError: No module named 'openmm'`. Since all 2,169 downloaded
structures are mmCIF, that failed on every one of them.

Rather than add OpenMM (~180 MB) for a format biotite already reads, the
barnaba path converts each structure to PDB first and maps the identifiers
back, so the output table still carries author numbering. The conversion
renumbers deliberately: PDB allows four columns for the residue number, one for
the chain and three for the residue name, and the extended chemical component
dictionary now issues five-character codes. `tests/test_cif_to_pdb.py` checks
that residue and pair counts survive the round trip.

Barnaba's annotation is purely geometric -- it uses heavy-atom donor/acceptor
distances -- so it needs no hydrogens. biotite's own `base_pairs_edge` does need
them, which is why it cannot supply Leontis-Westhof families for crystal
structures and is only used here for geometry and the `builtin` annotator.


## Two filters that silently emptied the table

Both were found by measuring before committing to a full run, and both failed
quietly rather than erroring, which is why each needed a regression test.

**Pairs were detected one chain at a time.** In a two-strand duplex every pair
is inter-chain, so per-chain detection returns nothing at all. 157D, 165D and
12AA each came back with zero pairs. Detection now pools every chain of a
structure and each row carries `i_chain`, `j_chain` and `inter_chain`; sequence
separation is applied only within a chain, since across chains it would discard
the first pairs of every duplex.

**`--min-length` was applied per chain.** The RCSB search filters on the whole
entry's `deposited_polymer_monomer_count`, so a 24-nt duplex passes as one
entry and then had both its 12-nt strands dropped, removing the entry from the
table without counting as a failure. The flag now means nucleotides per
structure, matching the search, and short structures are reported in the
summary.

On a 13-structure sample this took the table from 377 pairs over 10 structures
to 424 pairs over 13, with 47 inter-chain pairs recovered and the Deenalattha
mismatch count up from 49 to 66. Yeast tRNA-Phe still recovers 21/21 cloverleaf
pairs.

## The LW families came back empty

`annotate_chain` looked up `(resseq, insertion_code)` while the annotators
returned `(resseq, chain_id)`, so no lookup ever matched and a full run finished
with `0.0%` typed -- output that looks merely empty rather than broken. All
three annotators and the merge now share one `pair_key(chain, resseq,
insertion)`, `tests/test_pair_keys.py` asserts the two sides agree, and a
typing annotator that types nothing now exits non-zero instead of writing a
useless table.


## Why one deposition ended a 2,169-file run

Barnaba calls `sys.exit(1)` when it cannot use a structure -- `nucleic.py:86`
and about nine other places. `SystemExit` derives from `BaseException`, not
`Exception`, so a handler written as `except Exception` does not catch it and
the process ends wherever that file happens to fall in the run. The loop now
catches `(Exception, SystemExit)` and leaves `KeyboardInterrupt` alone so Ctrl-C
still works.

The structure that triggered it, 1QZA, is a phosphate trace: 75 atoms, every one
named `P`, no base atoms at all. No base pair can be defined in it. Such
depositions are now detected before the annotator is called -- a structure needs
at least two residues with a computable base centroid -- and are reported as
skipped rather than as failures. `tests/data/1qza.cif` keeps it as a fixture.

Because this loop is long and has now died twice, it checkpoints every
`--checkpoint-every` structures (200 by default) to `<out>.partial<suffix>`, and
`--resume` picks up from there, skipping structures already in the table. The
partial file is removed once the full table is written.

Barnaba narrates every file and modified nucleotide to stderr, which buries the
progress lines over thousands of structures, so that output goes to
`<out>.annotator.log`.


## Phase 1 result

137,678 pairs from 2,081 structures, 77.2% carrying a Leontis-Westhof family,
one failure in 2,169 files.

## The last failure, and a contamination risk behind it

9A0V failed with `KeyError: 'pdbx_PDB_ins_code'`. It is an integrative/hybrid
deposition: it omits the insertion code and most `auth_*` fields, and biotite
reads the insertion code unconditionally. `read_structure` now fills absent
optional columns and retries, so any similarly sparse entry parses.

Parsing it was the smaller half. Integrative models carry coordinates computed
from restraints, and those restraints frequently include chemical probing --
the very signal this project conditions on. Training on them would be circular,
so `annotate_pairs` now excludes entries carrying `ihm_*` categories by default
and reports the count; `--include-integrative` keeps them.

Entries already in a table may be integrative if they happened to parse
cleanly. `scripts/summarize_pairs.py --structures data/structures` cross-checks
the table against the files and names them, so a re-run is only needed if it
finds any.

## Reading the table

`scripts/summarize_pairs.py` reports the split that decides what can be
trained. Barnaba's vocabulary, from `barnaba/functions.py`:

| Label | Meaning |
|---|---|
| `WCc` | canonical Watson-Crick (AU with >1 H-bond, CG with >2) |
| `GUc` | wobble |
| `<edge><edge>c/t` | edges W, H or S with cis or trans glycosidic bond |
| `<edge><edge>x` | glycosidic atoms absent, cis/trans undetermined |
| `XXX` | a close contact that failed the angle or H-bond tests: not a pair |

Canonical is `WCc` and `GUc`; everything else typed is non-canonical, which is
the population INF-nwc scores and on which every published method sits near
zero for orphan RNAs.


## Reading the non-canonical count critically

`WWc` is not a family barnaba assigns positively. It is what remains when the
canonical promotion fails: a cis-WW pair becomes `WCc` only for A-U with more
than one heavy-atom H-bond or C-G with more than two, and `GUc` only for G-U
with more than one. A real C-G showing only two contacts under 3.3 A stays
`WWc` and is then counted as non-canonical.

So `WWc` mixes genuine non-canonical cis-WW geometry with canonical pairs
demoted by a threshold, and only the base composition tells them apart.
`summarize_pairs.py` reports that composition for `WCc`, `GUc` and `WWc`: A-U,
C-G and G-U inside `WWc` are demoted canonicals, anything else is real. It also
flags compositions that should not appear in `WCc` or `GUc` at all.

## Which pair set is the reference

Rows in the table are the geometric detector's pairs, typed by barnaba where
the two agree. Pairs the detector finds that barnaba does not type come through
with an empty `lw`. That disagreement is the detector being more permissive,
not missing annotation, so for anything compared against published INF numbers
the reference network should be barnaba's typed pairs rather than every row.


## Phase 2: RMDB

RMDB's Django site was retired in 2026. The archive is now a static GitHub
Pages mirror: entry metadata is Markdown with YAML front matter in
`DasLab/rmdb.github.io`, and every RDAT file is a GitHub Release asset across
five subcategory releases. The old `/repository/entry/download/<id>/rdat/`
route is gone, so `fetch_rmdb.py` was rewritten around the mirror: each entry's
front matter declares its own `rdat:` URL, which is read from the data rather
than assumed.

    python -m rnareact.data.fetch_rmdb catalogue
    python -m rnareact.data.fetch_rmdb fetch --one-dimensional --max-constructs 50
    python -m rnareact.data.fetch_rmdb ingest

1,024 entries, of which 596 carry a probe that gives per-nucleotide
reactivity and 367 are single-construct.

### What the RDAT parser was getting wrong

Written from the format specification with no real file to check against, it
failed badly on the archive:

* **RDAT is TAB-delimited.** Splitting on a space put the first space of a
  multi-word value into the key, so `NAME\t16S rRNA, h44, E. coli` produced the
  key `NAME\t16S` and every header field came back empty, while `REACTIVITY`
  lines still parsed because their key is followed by spaces.
* **SEQPOS carries the base**: `A1430`, not `1430`, and library entries use `X`
  for an unspecified base, so the prefix cannot be a fixed alphabet.
* **Two dialects exist.** About half the sampled entries write
  `DATA:n` / `DATA_ANNOTATION:n` where the rest write
  `REACTIVITY:n` / `ANNOTATION_DATA:n`. Only the latter was handled, so those
  entries yielded no traces at all.
* **The probe is usually an entry-level annotation**, not a per-trace one.

### Not every trace is a reactivity

A DATA-dialect entry interleaves, per replicate, the reactivity itself
(`REACTIVITY:rho` or `REACTIVITY:theta`, mean about 1), the raw sequencing read
counts behind it (`READS`, mean in the thousands) and the error bars
(`REACTIVITY_ERROR`), plus no-modifier background controls. Ingesting every
trace makes most of a reactivity table read counts: one 99-nt entry alone
contributes three reactivity traces and seven that are not. `ingest` keeps only
reactivity traces and reports what it skipped; `--keep-all-traces` overrides.

`rho` and `theta` are different reactivity definitions on different scales, so
the `datatype` column is carried through rather than collapsed.

Entries whose modifier is MOHCA or similar are through-space cleavage
experiments: their values are counts over pairs of positions, not a reactivity
per residue. `--one-dimensional` excludes them.


### The probe is the modifier, not the buffer

`chemical` holds the buffer and any ligand -- MgCl2, NaCl, HEPES, FMN. Reading
it as the probe labelled 1,391 of 2,242 real traces (62%) with values like
`mgcl2:10mm` and `nacl:1m`, burying the four probes that were actually there.
Only `modifier` and `probe` name the probe now.

The conditions are not discarded: they go in their own `conditions` column,
because for a riboswitch the ligand concentration distinguishes the bound from
the free state and the reactivity profile differs between them. That is signal
for this project, not noise -- `FMN:200uM` against `FMN:0uM` on the same
construct is a pair of profiles over one sequence.


## Phase 3: the join

    python -m rnareact.data.join_benchmark sequences
    python -m rnareact.data.join_benchmark match

This is the step that bounds the project. Phase 1 gave pairs for ~2,100
structures and phase 2 reactivity for 596 probed entries, but training is
limited to sequences present in both.

Matching is **local**, not global. RMDB constructs are synthesised with
flanking adapters -- the archive's own offsets reach -37 -- so the structured
RNA is a substring of the construct. On the validating example, ADD140 and
ADDRSW entries are 128-155 nt constructs whose 70-71 nt aptamer matches PDB
1Y26 (the *V. vulnificus* add adenine riboswitch) at 100% identity. Scored
globally that would look like a poor match; locally it is exact.

Because ~2,500 chains against 596 constructs is too many full alignments,
candidates are prefiltered on shared 12-mers and only those are aligned with
Smith-Waterman.

`match` also reports how much non-canonical geometry sits inside the matched
structures, which is the quantity the endpoint is scored on -- a match whose
structure is pure duplex adds reactivity but teaches nothing about INF-nwc.

### Probe versus concentration

Dilution and concentration series write the strength into the modifier itself:
`1M7:1/2x`, `DMS:0.125pct`. Left alone, each dilution becomes a separate probe
category, splitting the reagent from its strength. `probe` now carries the
reagent and `probe_qualifier` the strength.


## Join result, and two things it hides

    python scripts/summarize_matches.py

2,459 matches: 164 RMDB entries against 247 structures, 37,598 pairs of which
7,550 are non-canonical, 190 structures carrying at least ten. That is a
workable dataset -- Deenalattha et al. generalised from 37 motifs and Melfi et
al.'s benchmark was three NMR targets -- but the match count overstates it in
two ways.

**Identity is a tier, not a flag.** The matcher's floor is 0.90 and the 25th
percentile is 0.944, so a quarter of matches are homologues rather than the
same molecule. At 94% identity about one position in seventeen differs, and at
a differing position the reactivity was measured on a different base from the
one in the structure. Transferring reactivity there writes a label error.
`summarize_matches.py` splits the table into exact, high, moderate and
homologous tiers and reports the non-canonical geometry in each, so the
training set can be drawn from the tiers that support direct transfer and the
rest used, if at all, with that known.

**The matches are many-to-many.** One riboswitch is solved a dozen times and
probed under a dozen conditions. Structures reached through the same RMDB entry
are the same molecule, so connected components of the structure-entry graph
give the count that matters. A split drawn at random over structures puts the
same riboswitch in train and test and reports a score that means nothing; the
split has to be drawn over components.


## How many molecules, really

    python scripts/cluster_matches.py

`summarize_matches.py` counts molecules as connected components of the
structure-entry graph, which is single-linkage and chains: one entry matching
structures X and Y, and another matching Y and Z, merges X with Z however
unrelated they are. On the real table that gave 21 components for 247
structures with only 3 singletons -- the signature of chaining, not of
redundancy.

`cluster_matches.py` clusters the matched chains on their own sequences
instead, with cd-hit-est where it is on PATH (`environment.yml` installs it)
and a greedy aligner otherwise, and reports families at 95%, 90% and 80%
identity along with the non-canonical geometry in each.

The family count at the threshold you intend to split on is the effective size
of the dataset. A model trained on 200 structures drawn from 20 families has
seen 20 things, and a split drawn over structures rather than families reports
a number that means nothing.


## Phase 4: splits

    python -m rnareact.data.split_orphan --mode lofo --min-non-canonical 50
    python -m rnareact.data.split_orphan --mode grouped

Clustering the matched chains on their own sequences gives 59 families at 95%
identity (55 at 80%), not the 21 that chaining suggested. The families are the
canonical model systems: RNase P (72 chains), the Tetrahymena group I intron
(27), yeast tRNA-Phe (19), the adenine riboswitch (1Y26 and 4TZX, which merge
at 80% as they should), the TPP riboswitch, the 7SK hairpin, and 44 singletons.

The constraint is not the family count but the concentration: only 8 families
carry 50 or more non-canonical pairs, and the largest holds about a third of
them. The rich families are the tertiary-structure-heavy ones -- RNase P, the
group I intron, tRNA -- which is where non-canonical geometry lives.

So `lofo` is the default. With tens of families and a handful of rich ones a
single held-out test set is noise; leave-one-family-out gives a distribution
over 8 meaningful folds and each held-out family is an orphan by construction,
which is the condition Bahai et al. showed every published method fails. A
family too small to test on stays in training rather than being discarded.

`grouped` balances whole families across train/val/test on non-canonical pair
count rather than structure count, placing the heaviest family first so it
cannot land in a small part. Both modes assert that no family spans parts.


## Phase 5: the distance regression

    python -m rnareact.data.build_training_table --deenalattha-only

Deenalattha et al. showed reactivity predicts specific inter-atomic distances
across a non-canonical pair: A-G from P-P (R^2 0.51, n=122), C-A from O3'-C2'
(0.51, n=48), C-C from O3'-OP2 (0.64, n=35). That premise is testable at far
larger n before any structure module exists, which is why it comes first.

Building it needs the correspondence between construct and chain, not just the
fact that they match: the construct carries adapters, so its position 37 is
some residue of the chain and which one depends on what the alignment skipped.
`align_mapping` supplies that; `residue_reactivity` puts a value on each
residue; the table then carries, per pair and per trace, the reactivity at both
ends, a window around each, the atom-pair identity and the measured distance.

### Validating the transfer chemically

Whether reactivity lands on the right residues is not a software question. 1M7
acylates the flexible 2'-OH of an unconstrained nucleotide, so a paired and
stacked residue is protected. On PDB 1Y26 with RMDB ADDRSW_1M7_0006, paired
residues read a median of 0.061 against 0.254 at unpaired positions -- 4.2-fold,
p = 3.5e-4. Shifting the mapping by three residues collapses it to p = 0.33.
`tests/test_reactivity_transfer.py` keeps both the signal and that negative
control.

### Splits under real concentration

One family (RNase P, 9OV3) holds 60% of the non-canonical pairs, not the ~39%
a simulation suggested. Two consequences:

* Balancing a grouped split on weight alone then produced a validation set of
  **one** family -- model selection on a single molecule. `--min-families`
  now puts a floor on distinct families per part, repaired after the weight
  pass by moving the lightest families out of the fullest part.
* Each row carries a `weight` of 1/sqrt(family non-canonical count), normalised
  to mean 1, so the loss can equalise families without discarding structures
  as capping would. RNase P weights 0.053.

Families whose pairs are all canonical stay in the split as training data --
they still carry reactivity and canonical geometry. Only being a LOFO test fold
requires non-canonical pairs.
