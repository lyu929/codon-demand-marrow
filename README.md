# Codon demand and translation cost across mouse bone marrow cell types

A reproducible pipeline asking whether cell types within one tissue differ in
which codons their mRNA pool calls for, and whether that changes how long an
average codon takes to translate.

**Result.** Marrow cell types demand clearly different codon mixes — far beyond
chance under two independent nulls — yet an average codon takes almost the same
time in all of them. Progenitors are about 0.5% slower than mature cells, in
every mouse. The position of granulocytes turns out to reflect two genes rather
than the cell type, which is why every conclusion here is reported next to a
control with the most abundant genes removed.

The analysis runs on public data: Tabula Muris FACS/Smart-seq2 marrow cells,
Ensembl 110 coding sequences, and ribosome dwell times measured by Gobet et al.

---

## The three layers

```
reference ─┐
           ├─> codons ─> demand ─> cost ─> figures
cells ─────┘
```

| Layer | Question | Output |
|---|---|---|
| **A — cells** | Does the pipeline recover the known cell types? | clusters, markers, 15 types with ≥ 50 cells |
| **B — demand** | Which codons does each type's mRNA call for? | 15 × 61 demand table, two permutation tests |
| **C — cost** | Weighted by measured dwell times, how slow is an average codon? | cost per type, controls, sensitivity table |

`reference` depends only on the genome annotation and `cells` only on the
experiment, so neither waits for the other. Everything after them joins the two.

---

## Quick start

```bash
git clone https://github.com/lyu929/codon-demand-marrow
cd codon-demand-marrow

python -m venv .venv && source .venv/bin/activate
pip install -e ".[cluster,dev]"

codon-demand fetch        # eight files, once; it reports each size as it goes
codon-demand run          # full pipeline; figures/ and tables/ appear
```

Without the clustering extras (`umap-learn`, `phenograph`) everything except the
`cells` stage still runs, and the whole test suite passes — the heavy
dependencies are imported inside the one stage that needs them.

`scprep`, which the homework used for normalisation and PCA, is deliberately not
a dependency. It is an unmaintained wrapper whose two calls here resolve to
`sklearn.preprocessing.normalize` and `sklearn.decomposition.PCA`, which
`cells/embed.py` now calls directly — bit-identically, as
`tests/test_scprep_equivalence.py` asserts against `scprep` itself. Keeping it
would also break installation: its metadata makes pip downgrade and rebuild
pandas, which fails on current Python.

### Working with it

```bash
codon-demand info                     # config in force, inputs present, cache state
codon-demand run --to demand          # stop after the permutation tests
codon-demand run --force-from cells   # recompute from a stage onwards
codon-demand figures --only fig4_cost # redraw one figure from cached results
codon-demand tables                   # rewrite every result table
codon-demand clean --stage cost       # drop one cached stage
```

Stages are cached on disk and keyed by a hash of the config sections they
depend on, so changing a filter cut-off invalidates what it should and nothing
else. The cache cannot see a change to the *code*, which is what `--force-from`
is for.

---

## What the pipeline checks about itself

Four things in this analysis fail silently rather than loudly. Each has a guard
that stops the run.

| Failure | Why it is silent | Guard |
|---|---|---|
| Reading frame off by one | Produces a complete, plausible codon table | Translate β-actin and compare to the known protein; recount one codon by hand; count in-frame stops (`reference/codon_counts.py`) |
| Gene symbols not matching Ensembl | Unmatched genes drop out; demand is computed from the rest | Match rate measured and compared to a floor; the run stops below it (`reference/gene_map.py`) |
| A cell type missing from the group lists | It vanishes from the headline comparison | Every type above the size cut-off must be named and grouped exactly once (`cells/types.py`) |
| A truncated download | The file exists and parses, with fewer genes | Bytes received checked against the server's own `Content-Length`, plus a floor that catches an HTML error page served as success (`io/sources.py`) |
| A host that refuses scripted downloads | One missing input blocks a stage much later | A descriptive `User-Agent` (urllib's default draws a 403 from GtRNAdb), and a refused fetch ends in instructions naming the download page and the destination path (`io/sources.py`) |

Compositional data gets its own guard: codon shares sum to 1, so differences are
taken after a centred log-ratio transform, never by subtraction, and a zero
share raises instead of becoming `-inf`.

---

## Analysis decisions

Each of these could have gone the other way. They are in `config/default.yaml`,
not buried in code, and `analysis/sensitivity.py` re-runs the whole cost
calculation under the alternatives.

**Fixed QC cut-offs, not percentiles.** A percentile rule removes a fixed
*share* of cells whatever their quality, and since cell types differ in RNA
content it removes them unevenly — here it would drop 46% of pre-B cells but
13% of Slamf1⁻ progenitors. A filter that depends on cell type is the wrong tool
for an analysis that compares cell types. The percentile rule is kept as a
sensitivity variant.

**TPM, not raw reads.** These are full-length Smart-seq2 reads, so a long
transcript yields more reads per molecule. Demand multiplies abundance by codon
count, which is itself proportional to length — raw reads would count length
twice. The uncorrected version is one of the variants.

**Measured dwell times, not tAI.** Gobet et al.'s A-site times are a real
measurement from the wrong tissue (liver); tAI is tied to no tissue but is a
proxy built from tRNA gene copy numbers. Both are computed. The progenitor gap
holds for all eight mammalian dwell-time tables and reverses under tAI — a
finding, not a footnote.

**Two permutation nulls.** Shuffling labels over cells is very sensitive but
cells from one mouse are not independent. So cells are also pooled into one
profile per cell type per mouse and labels shuffled *within* each mouse, which
leaves any mouse effect intact. Reporting both is the point: if they disagreed,
the first was measuring the wrong thing.

**Controls with the top genes removed.** Reported at every cut-off from 1 to 500
genes, not just one. The granulocyte result exists because of this: with all
genes they rank 7th of 15, without *S100a8* and *S100a9* they are the fastest
type, and they stay fastest at every cut-off tried.

---

## Layout

```
src/codon_demand/
├── config.py            typed config, validated before any data is read
├── pipeline.py          the six stages and their dependency graph
├── cli.py               fetch / run / figures / tables / info / clean
├── report.py            writes every quoted number to tables/
├── io/
│   ├── sources.py       the eight inputs, their URLs, size verification
│   ├── fasta.py         streaming FASTA reader
│   └── cache.py         stage artifacts, fingerprinted by config
├── reference/           genome annotation only — no experiment
│   ├── genetic_code.py  the canonical 61-codon axis
│   ├── transcripts.py   one coding sequence per gene
│   ├── gene_map.py      symbol → Ensembl, with MGI synonyms
│   ├── codon_counts.py  gene × 61 table + the three frame checks
│   ├── dwell.py         Gobet et al. Dataset S1
│   └── tai.py           tRNA genes → tAI
├── cells/               experiment only — no annotation
│   ├── load.py  qc.py  abundance.py  markers.py  types.py
│   └── embed.py         normalisation, PCA, UMAP, PhenoGraph (no scprep)
├── analysis/
│   ├── composition.py   CLR, Aitchison distance, the variance statistic
│   ├── demand.py        codon demand per cell and per type
│   ├── permutation.py   both nulls
│   ├── cost.py          cost, spreads, gaps, bootstrap
│   └── sensitivity.py   the variant harness
└── figures/             one module per report figure
```

Only the codon axis in `reference/genetic_code.py` defines codon order. Every
61-long vector in the project is indexed by it, because mixing two orders would
mispair codons with dwell times and still produce numbers.

---

## Tests

```bash
pytest                       # 242 passed, 2 skipped, about three seconds
pytest --cov=codon_demand    # 100% on analysis/ and the codon axis

# 256 with the optional packages present: two files skip by default.
#   tests/test_embed_stage.py          needs the `cluster` extra
#   tests/test_scprep_equivalence.py   needs `pip install --no-deps scprep decorator`
# Neither is required to pass, so the default install is not weakened by them.
```

Coverage is uneven on purpose. Everything that computes a reported number —
`analysis/`, `reference/genetic_code.py`, `cells/types.py`, `cells/abundance.py`
— is at 100%. The loaders, the downloader and the stage orchestration are lower,
because exercising them means the real inputs; they are checked by
running the pipeline, not by the suite.

The suite is built around three ideas.

**Equivalence with the original analysis.** `tests/test_composition.py` and
`tests/test_permutation.py` carry the formulas as they were first written, as
`*_reference` functions, and assert the package reproduces them to 1e-12. This
refactor is only trustworthy if the numbers did not move.

**Breaking the guards on purpose.** A check never seen to fire is not known to
work, so the frame check is tested against a deliberately shifted sequence, the
match-rate floor against a bad join, and the cache against a mismatched config.

**Known answers on synthetic data.** `tests/test_integration.py` builds a small
dataset with a planted signal and asserts both permutation tests find it, that
removing the responsible gene collapses it, and that flat dwell times remove it
— i.e. that the tests detect signal, and only signal. `tests/test_embed_stage.py`
does the same for the clustering stage: three planted populations must come back
out, and no cluster may mix two of them.

`cells/embed.py`'s clustering is not unit-tested: it is a thin wrapper over
`umap-learn` and `phenograph`, and testing it would mostly test them. Its
normalisation and PCA are tested, against `scprep` itself, to prove that
dropping that dependency did not move any number. Its
filtering and marker logic (`cells/qc.py`, `cells/markers.py`) is pure and is
covered — including the claim that a percentile rule loses an uneven share of
each cell type, which is the reason fixed cut-offs are used.

---

## Reproducibility

- One seed (`statistics.seed`) drives PCA, UMAP, PhenoGraph, every shuffle and
  every bootstrap. PhenoGraph runs Leiden because its default ignores the seed,
  which would renumber clusters — and so every figure — between runs.
- A run is described by `config/default.yaml` plus the code version. No analysis
  module carries a default the config does not set.
- `codon-demand tables` writes every number the report quotes to `tables/`,
  with scalars in `summary.json`, so a sentence can be checked against a file.
- A download is verified against the server's `Content-Length`, never against a
  size written into the code: an earlier version carried hand-estimated sizes
  and rejected a complete archive as truncated. Each file's real size is
  recorded in `data/sizes.json` on the first clean fetch, so later runs compare
  against a measured number. `Source.sha256` pins a file outright once a release
  records one.

---

## Data

| Source | Used for |
|---|---|
| [Tabula Muris](https://doi.org/10.1038/s41586-018-0590-4) FACS/Smart-seq2 | marrow counts, cell type labels, mouse and sort gate |
| [Ensembl 110](https://ftp.ensembl.org/pub/release-110/) | coding sequences and transcript lengths |
| [MGI marker list](https://www.informatics.jax.org/downloads/reports/) | current gene names for renamed symbols |
| [Gobet et al. 2020, PNAS](https://doi.org/10.1073/pnas.1918145117) Dataset S1 | ribosome A-site dwell times |
| [GtRNAdb](https://gtrnadb.ucsc.edu/) | tRNA gene copy numbers, for tAI |

Methods also use dos Reis et al. 2004 (tAI), McInnes et al. 2018 (UMAP) and
Levine et al. 2015 (PhenoGraph).

## License

MIT. The input datasets carry their own licences and are not redistributed here.
