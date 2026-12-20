"""Codon demand and translation cost across mouse bone marrow cell types.

Three layers, each built on the one before:

* **A, cells** -- counts to QC to clusters to cell types (:mod:`codon_demand.cells`)
* **B, demand** -- which codons each cell type's mRNA pool calls for
  (:mod:`codon_demand.analysis.demand`)
* **C, cost** -- that demand weighted by measured ribosome dwell times
  (:mod:`codon_demand.analysis.cost`)

The reference layer (:mod:`codon_demand.reference`) depends only on the genome
annotation, never on the experiment, so it is computed and cached separately.
"""

__version__ = "1.0.0"

__all__ = ["__version__"]
