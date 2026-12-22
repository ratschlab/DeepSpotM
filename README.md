# DeepSpot-M: a multimodal foundation model for transcriptome-wide virtual spatial transcriptomics from histology

[![CI](https://github.com/ratschlab/DeepSpotM/actions/workflows/ci.yml/badge.svg)](https://github.com/ratschlab/DeepSpotM/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/deepspotm)](https://pypi.org/project/deepspotm/)
[![Python versions](https://img.shields.io/pypi/pyversions/deepspotm)](https://pypi.org/project/deepspotm/)
[![License: PolyForm NC](https://img.shields.io/badge/License-PolyForm%20NC%201.0.0-yellow.svg)](LICENSE)
[![medRxiv](https://img.shields.io/badge/medRxiv-2026.06.19.26356060-blue)](https://doi.org/10.64898/2026.06.19.26356060)
[![Model on HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-Model-orange)](https://huggingface.co/ratschlab/DeepSpotM)
[![TCGA atlas](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-TCGA%20atlas-orange)](https://huggingface.co/datasets/ratschlab/TCGA_virtual_spatial_transcriptomics_atlas)
[![HEST Xenium](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-HEST%20Xenium-orange)](https://huggingface.co/datasets/ratschlab/HEST_Xenium_virtual_spatial_transcriptomics)

**Authors**: Kalin Nonchev, Sebastian Dawo, Karina Silina, Viktor Hendrik Koelzer, and Gunnar Rätsch.

The preprint is available [here](https://doi.org/10.64898/2026.06.19.26356060).

## News

  - [11.2026] DeepSpot-M beyond oncology: our new study [Virtual spatial transcriptomics links kidney histopathology to disease-associated molecular programs](https://www.medrxiv.org/content/10.64898/2026.11.17.26368273v1) releases the [KPMP virtual spatial transcriptomics atlas](https://huggingface.co/datasets/ratschlab/KPMP_virtual_spatial_transcriptomics_atlas) (1,534 kidney biopsy slides from 476 participants, 5.46M spots) and [KPMP Xenium virtual spatial transcriptomics](https://huggingface.co/datasets/ratschlab/KPMP_Xenium_virtual_spatial_transcriptomics) (1.64M cells), with 19,338 genes each.
  - [09.2026] Introducing [Aurora](https://www.auroraomics.org) - a no-code platform for virtual spatial transcriptomics from H&E images. Aurora makes virtual spatial transcriptomics accessible without requiring users to have their own GPUs, with a fully automated workflow designed to ensure that spatial transcriptomics predictions are performed correctly. Try the interactive [Aurora demo](https://www.auroraomics.org/demo).



## Do you want to generate virtual spatial transcriptomics data using your H&E images?

We introduce DeepSpot-M, a multimodal foundation model that maps a histology image tile to
spatial gene expression. It tokenises a 224x224 H&E tile with a LoRA-adapted
pathology foundation backbone (Midnight) and lets each gene query attend to the
patch tokens through a cross-attention gene decoder. A gene router hypernetwork
generates gene-specific output projections from frozen biological embeddings drawn
from DNA, RNA, protein, single-cell and text foundation models (Evo 2, Orthrus,
ProtT5, scGPT, Apertus). Because genes are represented as queryable embeddings
rather than fixed outputs, one model predicts transcriptome-wide expression and
genes it never saw during training.

![DeepSpot-M model overview](assets/model_overview.png)

**Fig. DeepSpot-M predicts transcriptome-wide spatial gene expression from histology.**
A 224x224 H&E tile is tokenised into spatial patch embeddings by a LoRA-adapted
pathology foundation model. A cross-attention gene decoder lets each gene query
independently attend to patch tokens via multi-head attention, and a gene router
hypernetwork generates gene-specific output projections from frozen biological
embeddings drawn from DNA, RNA, protein, single-cell and text foundation models.
This design enables zero-shot prediction of genes at inference time.

> ⚠️ **Research use only. Not for clinical or diagnostic use.**

## Install

```bash
pip install deepspotm
```

Python 3.10 or newer. The `predict_wsi.py` example additionally needs pyvips and
anndata, available as an extra:

```bash
pip install "deepspotm[wsi]"
```

To track the development branch instead:

```bash
pip install git+https://github.com/ratschlab/DeepSpotM.git
```

## Usage

```python
from deepspotm import DeepSpotM

# Loads config.json + model.safetensors + tokens.csv from the HF repo.
# The Midnight backbone is built offline from a bundled config and its
# weights come from the checkpoint, so no network access to kaiko-ai/midnight.
model, image_processor = DeepSpotM.from_pretrained(
    "ratschlab/DeepSpotM",
    source="scgpt",   # one of evo2, orthrus, prott5, scgpt, apertus
)

import torch
tile = image_processor(my_pil_tile).unsqueeze(0)   # 224x224 H&E tile
with torch.no_grad():
    expression, _, _ = model(tile)                 # (1, n_genes)

# Map the output vector to gene symbols (column i is model.gene_names[i]).
preds = dict(zip(model.gene_names, expression.squeeze(0).tolist()))
```

The model predicts the ~19k-gene panel in `tokens.csv`, ordered by
`model.gene_names`, so output column `i` is `model.gene_names[i]`.
`from_pretrained` also accepts a local directory containing the three files.

To predict only specific genes, pass them to `predict_genes`. This is faster because
only those gene queries are computed.

```python
vals = model.predict_genes(tile, ["EPCAM", "CD3D", "PTPRC"])   # (1, 3)
vals = model.predict_genes(tile, "EPCAM")                       # (1, 1)
```

### Command line

Most users start from a whole-slide image.
[`examples/predict_wsi.py`](examples/predict_wsi.py) reads a slide, tiles it on a
224-px grid at native (~20x) resolution, drops background, predicts per tile, and
writes a spatial AnnData (`.h5ad`) — the same format as the TCGA atlas, ready for
scanpy / squidpy. It needs `pyvips` and `anndata` (`pip install pyvips anndata`).

```bash
# one slide -> one .h5ad (full ~19k-gene panel)
python examples/predict_wsi.py slide.svs -o slide.h5ad

# a folder of slides -> one .h5ad each, scoring three marker genes
python examples/predict_wsi.py slides/ -o out/ --genes BRAF CD37 COL1A1
```

For already-cut 224x224 tiles, [`examples/predict.py`](examples/predict.py) scores a
single tile or a folder of tiles and prints the top genes per tile or writes a CSV:

```bash
python examples/predict.py tile.png --genes BRAF CD37 COL1A1
```

Run either script with `--help` for the full options (`--source`, `--genes`,
`--device`, background filtering, and more).

## Tutorial

[`examples/predict_tcga_skcm.ipynb`](examples/predict_tcga_skcm.ipynb) runs
DeepSpot-M end to end on a whole-slide TCGA-SKCM H&E image. It downloads an
open-access slide, tiles it into 224x224 patches, predicts BRAF, CD37 and COL1A1,
and overlays the predictions on the tissue, reproducing the example shown in the
[TCGA virtual spatial transcriptomics atlas](https://huggingface.co/datasets/ratschlab/TCGA_virtual_spatial_transcriptomics_atlas).

The published atlas predictions for the trained cancer types, melanoma among them,
used cancer-specific finetuned models. The tutorial uses the base released model in
zero-shot mode, so its maps look softer than the finetuned atlas.

## TCGA virtual spatial transcriptomics atlas

We applied DeepSpot-M to TCGA and released a virtual spatial transcriptomics atlas of
28,664 whole-slide images across 32 cancer types, with 295.3 million spots from
10,865 patients. The data lives at
[ratschlab/TCGA_virtual_spatial_transcriptomics_atlas](https://huggingface.co/datasets/ratschlab/TCGA_virtual_spatial_transcriptomics_atlas).

Each sample is a gzip-compressed AnnData stored as
`data/<cancer>/<FF|FFPE>/<slide_id>.h5ad.gz`. `X` holds the predicted log1p-CPM
expression over the full transcriptome, and `metadata.csv` lists every sample with
its cancer type, slide type and number of spots.

The dataset is gated, so request access and log in first.

```python
from huggingface_hub import login, snapshot_download
login(token="YOUR_HF_TOKEN")

repo = "ratschlab/TCGA_virtual_spatial_transcriptomics_atlas"

# one melanoma cohort (fresh-frozen and FFPE)
snapshot_download(repo, repo_type="dataset", local_dir="TCGA_data",
                  allow_patterns="data/TCGA_SKCM/*")

# all FFPE slides across every cancer type (use "data/*/FF/*" for fresh-frozen)
snapshot_download(repo, repo_type="dataset", local_dir="TCGA_data",
                  allow_patterns="data/*/FFPE/*")

# the whole atlas (large)
snapshot_download(repo, repo_type="dataset", local_dir="TCGA_data")
```

The dataset card shows how to load a sample and overlay predicted genes on the H&E.
We also release virtual single-cell Xenium profiles for the 59 HEST-1K samples at
[ratschlab/HEST_Xenium_virtual_spatial_transcriptomics](https://huggingface.co/datasets/ratschlab/HEST_Xenium_virtual_spatial_transcriptomics).

## Resources

- Package, [deepspotm on PyPI](https://pypi.org/project/deepspotm/)
- Model, [ratschlab/DeepSpotM](https://huggingface.co/ratschlab/DeepSpotM)
- TCGA virtual spatial transcriptomics atlas of 28,664 slides across 32 cancers, [ratschlab/TCGA_virtual_spatial_transcriptomics_atlas](https://huggingface.co/datasets/ratschlab/TCGA_virtual_spatial_transcriptomics_atlas)
- HEST-1K virtual single-cell Xenium profiles for 59 samples, [ratschlab/HEST_Xenium_virtual_spatial_transcriptomics](https://huggingface.co/datasets/ratschlab/HEST_Xenium_virtual_spatial_transcriptomics)

## Licenses

This project uses a split license.

- Code, [PolyForm Noncommercial 1.0.0](LICENSE). Non-commercial use only.
- Model weights, [CC-BY-NC-SA-4.0](WEIGHTS_LICENSE.md). Non-commercial, ShareAlike, with
  attribution.

See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for the backbone and
gene-embedding sources, all MIT or Apache-2.0.

## Papers Citing DeepSpot-M

<!-- CITATIONS:START -->
1. A. Beniwal, D. Chang, Cheng-Han Wu, Xuan Gong, and Kun-Hsing Yu "PathGeneLink: Constructing Evidence-Grounded Gene-Histomorphology Associations toward Morphology-Grounded Evaluation of Virtual Molecular Predictions." *arXiv* (2026). [DOI](https://doi.org/10.48550/arxiv.2611.38715)
2. Asier Antoranz, Madhavi Dipak Andhari, Jonathan Sai‐Hong Chui, Nikolina Dubroja, Pouya Nazari, Niels Vandermeulen, Katy Vandereyken, Jérémie Nsengimana, Canan Güvenç, Philip Georg Demaerel, Delphine Verstegen, Annemiek Leeman, Joanna Poźniak, Daniela Massi, Vincenzo Giorgi, Anna Szumera‐Ciećkiewicz, Piotr Lukasz Rutkowski, Paweł Teterycz, Antien L. Mooyaart, Sara Valpione, Veerle Boecxstaens, Thierry Voet, Olivier Govaere, and Francesca Maria Bosisio "Spatial single cell multi-omics identifies divergent melanoma-cell states associated with metastatic outcomes in thin primary melanomas." *bioRxiv* (2026). [DOI](https://doi.org/10.64898/2026.11.19.767941)
3. Kalin Nonchev, Yunsu Jang, Stellor Nlandu Khodo, Viktor Hendrik Koelzer, Gunnar Rätsch, and Matthias B. Moor "Virtual spatial transcriptomics links kidney histopathology to disease-associated molecular programs." *medRxiv* (2026). [DOI](https://doi.org/10.64898/2026.11.17.26368273)
4. Le-Yang Tao, Xuan Gong, Lu-Yuan Xie, A. Beniwal, Yu-Qi Tan, and Kun-Hsing Yu "SCOPE: Single-Cell Omics Prediction from Histology via RNA-Protein Prior Enhancement." *arXiv* (2026). [DOI](https://doi.org/10.48550/arxiv.2611.24104)
5. Thomas Batique, Kalin Nonchev, V. Koelzer, and G. Rätsch "Probabilistic uncertainty in virtual spatial transcriptomics from histology is largely redundant with the predicted mean." *bioRxiv* (2026). [DOI](https://doi.org/10.64898/2026.10.23.760875)
6. Ulysse McConnell, K. Nonchev, V. Koelzer, and G. Rätsch "Slide-level batch structure limits histology-guided supervision of transcriptomic foundation models." *bioRxiv* (2026). [DOI](https://doi.org/10.64898/2026.09.30.755585)
7. Ting-Jun Chen, and Stephanie C. Hicks "Pretrained gene representations transfer mean expression more broadly than spatial patterns in virtual spatial transcriptomics." *bioRxiv* (2026). [DOI](https://doi.org/10.64898/2026.09.15.751768)
8. Lucas Ni, Jian-Wen-Jian-Wen-Luo Luo, Wen-Tao Huang, and Chao Chen "GATE-ST: Gene-Aware Text-image Encoder for Spatial Transcriptomics." *arXiv.org* (2026). [DOI](https://doi.org/10.48550/arXiv.2609.38690)
9. Amos Muench, Jonathan Thielmann, Reduan Achtibat, Maximilian Dreyer, Philip Bischoff, Caroline Forsythe, Hamidreza Parand, Thomas Walter, David Horst, Sebastian Lapuschkin, Wojciech Samek, and Teresa G. Krieger "Concept-based explanation of gene expression prediction from H&E images." *arXiv* (2026). [DOI](https://doi.org/10.48550/arxiv.2608.16669)
10. Xin Luo, Yi-Cheng Tao, Hao-Xuan Zeng, Su-Yuan Wang, Chen-Zi Ouyang, Meiqing Zhu, Kai Liu, Shui-Bing Chen, and Jie Liu "VOICE: A Vision-Omics Foundation Model Integrating Direct and Retrieval-Based Prediction of In-situ Single-Cell Gene Expression." *arXiv.org* (2026). [DOI](https://doi.org/10.48550/arXiv.2608.08366)
11. Gurumurthy Swaminathan "DERMA-Agent: An Agentic Framework for Prognostic Discovery in Pan-Cancer Pathology." *Research Square* (2026). [DOI](https://doi.org/10.21203/rs.3.rs-10428278/v1)
12. VANNA MARINA GIUSTI "Exploring the relationship between H&E-stained whole-slide images and genomic instability in ovarian cancer." *Padova Digital University Archive (Ateneo di Padova)* (2025). [DOI](https://openalex.org/W7250596899)
<!-- CITATIONS:END -->

*This list is automatically updated weekly via [GitHub Actions](.github/workflows/update-citations.yml) using the [Semantic Scholar](https://www.semanticscholar.org/), [OpenAlex](https://openalex.org/) and [OpenCitations](https://opencitations.net/) APIs.*

## Citation

DeepSpot-M: a multimodal foundation model for transcriptome-wide virtual spatial
transcriptomics from histology
([medRxiv, 2026](https://doi.org/10.64898/2026.06.19.26356060)).

```bibtex
@article{nonchev2026deepspotm,
  title={DeepSpot-M: a multimodal foundation model for transcriptome-wide virtual spatial transcriptomics from histology},
  author={Nonchev, Kalin and Dawo, Sebastian and Silina, Karina and Koelzer, Viktor Hendrik and R{\"a}tsch, Gunnar},
  journal={medRxiv},
  year={2026},
  doi={10.64898/2026.06.19.26356060},
  url={https://doi.org/10.64898/2026.06.19.26356060},
  publisher={openRxiv}
}
```

See also [CITATION.cff](CITATION.cff).

## Contact

For questions, please get in touch with [Kalin Nonchev](https://bmi.inf.ethz.ch/people/person/kalin-nonchev).

### Experimental neighborhood attention

For fine-tuning with spatial context, load the center-tile model as usual, then
call `model.enable_neighborhood()` **before constructing the optimizer**. For a
new model use `use_neighborhood=True` with at least two cross-attention layers.
This branch adds randomly initialized weights that need paired expression data
for training. Predictions still refer to the center tile.

Supply one mean-pooled backbone patch embedding per neighboring tile from the
same slide (excluding the center), plus its relative (x, y) offset in tile
units. Use the same preprocessing and physical scale for centers and neighbors.
For a frozen encoder in evaluation mode, these embeddings can be cached.

```python
# Example with N valid neighbors per center, all tensors on the model device.
batch, n_neighbors = neighbor_pixels.shape[:2]  # [B, N, C, H, W]
patches = model.backbone.forward_patch_tokens(neighbor_pixels.flatten(0, 1))
neighbors = patches.mean(dim=1).reshape(batch, n_neighbors, -1)
expression, _, _ = model(
    center_pixels,
    neighbor_embeddings=neighbors,  # [B, N, backbone.patch_dim]
    neighbor_offsets=relative_xy,   # [B, N, 2]
    neighbor_mask=valid_neighbors,  # optional [B, N] bool, True means present
)
```

Each updated gene query attends to neighboring tiles between decoder blocks
one and two. A per-gene sigmoid gate scales the residual update. Omitting
neighborhood inputs, or masking every neighbor of a center, uses the
center-only path. The same keywords are accepted by `predict_genes` and
`get_gene_attention_maps`; the latter still returns attention on center patches.
