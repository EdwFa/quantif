---
cursor:
  subagentId: "bc-f7499ce2-ffc4-50e8-b540-df5d88d4d2b2"
---

# RxRx1 data manifest, version 1

**Acquisition date:** 2026-09-25  
**Source:** [official RxRx1 download](https://www.rxrx.ai/rxrx1)  
**License:** CC BY-NC-SA 4.0  
**Status:** metadata and split frozen; classifier not yet frozen

## Downloaded artifacts

| Artifact | Official URL | SHA-256 |
|---|---|---|
| Metadata archive | `https://storage.googleapis.com/rxrx/rxrx1/rxrx1-metadata.zip` | `8919a2f5a09d428c8b1447febeb356441441edaf621734ec5d282e723202a36f` |
| `metadata.csv` | contained in metadata archive | `799ed719d2be136db29fef6fcb7a51ceb94d1de9d43421a49b16409329a2f1b7` |
| Metadata README | contained in metadata archive | `b72aba5e8ab78633502d5a5ef79dd194a430d296c71ac8aba5e6c010f1266d1d` |
| Metadata LICENSE | contained in metadata archive | `e66c269d4819aaab34b49ef5220c4ddab6756f21bb5180761a4eb8561f2b7bbd` |
| Embeddings archive | `https://storage.googleapis.com/rxrx/rxrx1/rxrx1-dl-embeddings.zip` | `a6f5d4ade5bf899d0f317b9d030ffbd63a8c823e8b07160c70b73fb10876759c` |
| `embeddings.csv` | contained in embeddings archive | `e38f50b74c45682ec9ce7e6407b891c953c27217be5e39b187d289320395a192` |

The embeddings are not approved for the confirmatory case study because their archive does not document how the representation model was trained. They may be used only for exploratory pipeline development unless leakage-free provenance is established.

## Verified metadata structure

```yaml
rows: 125510
columns:
  - site_id
  - well_id
  - cell_type
  - dataset
  - experiment
  - plate
  - well
  - site
  - well_type
  - sirna
  - sirna_id
experiments: 51
training_experiments: 33
held_out_experiments: 18
wells: 62755
sites_per_well:
  "2": 62755
classes: 1139
cell_types:
  HEPG2_sites: 27094
  HUVEC_sites: 59050
  RPE_sites: 27070
  U2OS_sites: 12296
well_types:
  treatment_sites: 112824
  positive_control_sites: 12194
  negative_control_sites: 492
```

There are no one-site wells in the downloaded metadata. All 62,755 wells contain exactly two retained sites.

The downloaded embeddings file contains 125,510 data rows, keyed by `site_id`, with 128 numeric feature columns (`feature_0` through `feature_127`).

## Deterministic model-selection split

For each cell type among the 33 original training experiments:

```text
key(experiment) =
SHA256("rxrx1-model-selection-v1|" + canonical_experiment_id)
```

The lowest-key experiment within each cell type is reserved for model selection:

| Cell type | Experiment | SHA-256 key |
|---|---|---|
| HEPG2 | `HEPG2-04` | `248b20cc087d9705006cde36ca6de3f49305c5dbbb78d84d344fdc5bee5993eb` |
| HUVEC | `HUVEC-12` | `0b026189eb4105898bdf0d0a0dd406b6c83c00839069d53224f39489c46e819c` |
| RPE | `RPE-01` | `160f5eda653fdf717e55bb9f5fafa11b53f633b024b6c8cc6dc6ca38c1d86f6d` |
| U2OS | `U2OS-01` | `020392086353e91842ade78a7c41c2ceb64c94826fbca3d189a782c40b23ec8e` |

The remaining 29 original training experiments are proper-training domains.

## Deterministic target-domain split

For each of the 18 original held-out experiments:

```text
key(experiment) =
SHA256("rxrx1-da-scp-v1|" + canonical_experiment_id)
```

Experiments are sorted by key within cell type. Target calibration receives 5 HUVEC, 2 RPE, 2 HEPG2, and 1 U2OS experiment. All remaining experiments are frozen test domains.

### Target calibration

| Experiment | SHA-256 key |
|---|---|
| `HEPG2-08` | `c07faae69ab3631fa2837fc110cb64259a7297965cb3e2db0888ae2ac9f4b0ac` |
| `HEPG2-09` | `ba8d27e577ea5f7469196a3aa4d577740b7b8f2b2ca9582b1215af7cc21d29e9` |
| `HUVEC-17` | `405190de7747c30de5cd99ad2db22ffcb576c14de1caa7ddf6461e8392ec293d` |
| `HUVEC-18` | `5d6ea3e96f5be547e1157bec00da2e7c0c135e6b439dda8a463889af497793df` |
| `HUVEC-20` | `0c94548a8961b61357a3acbd506d4c08bb4b65c0582b43993e6c9984401a5819` |
| `HUVEC-22` | `0d6883c5f14d3c72ca4ae42ff0f935e3c78f129c47b44cc85ec101bb9f656c7e` |
| `HUVEC-24` | `0697aff17419f28a4c50882c286b57f7f1d209cdc3762dcd91778a76e3ba0140` |
| `RPE-08` | `7857e4517b310d8834b2402657175f2da52b3869095072ef01723046b1032178` |
| `RPE-10` | `1ffdc5a4588a330b94faf3b3692cbe91f3acaeea6c61c344121c4079ca8c6605` |
| `U2OS-04` | `021d3228a673ba06d9671e5f59b7c566627d75e23cfca93f286eaf6a4c342773` |

Verified target-calibration counts:

```yaml
experiments: 10
wells: 12318
sites: 24636
classes: 1139
sites_by_cell_type:
  HEPG2: 4926
  HUVEC: 12318
  RPE: 4928
  U2OS: 2464
```

### Frozen target test

| Experiment | SHA-256 key |
|---|---|
| `HEPG2-10` | `c0a4a8673f1ad053e7d571a01e8d55fde8538af5f9b1d08c80bd01435fb0add3` |
| `HEPG2-11` | `f51cf18a8eba936c3d52450c1e04a6dc58632f3c44a6f9e19480ed6b52472d0d` |
| `HUVEC-19` | `85f8fbd86a20441038e1a026aa374b8434d99b8e2bec95e91bde7291995980de` |
| `HUVEC-21` | `6a85ae25390f39b737b55b9960e941af2c86be9668a04c25abbc09954e86b905` |
| `HUVEC-23` | `ae1984b9d7f736931ddec8cfe36632640df7cef577df3bf8e6e1cd5eb8551a4a` |
| `RPE-09` | `cc96e607be00e9a7eabf54386d8c7e2e3b395c1eca9e7834dea0ae6e1a6e4593` |
| `RPE-11` | `ea049e65d5b47f7cb43769b98d2f90876a7fa113f863dfc5edea749d21806d9f` |
| `U2OS-05` | `5e5d2b73c41c5edeb4e011af65afc89d26cdbe3874dc05b272b5d29b31441cf3` |

Verified frozen-test counts based only on metadata, not model outcomes:

```yaml
experiments: 8
wells: 9825
sites: 19650
classes: 1139
sites_by_cell_type:
  HEPG2: 4924
  HUVEC: 7390
  RPE: 4896
  U2OS: 2440
```

No predictions, scores, accuracy values, coverage values, or label-conditioned summaries from these eight domains were inspected while creating this manifest.

## Unresolved model blocker

The official WILDS CodaLab archive endpoint timed out from the current environment. More importantly, even a downloadable checkpoint must have a verified training and model-selection history before it can be considered locked.

The current machine has no detected NVIDIA runtime. Training a suitable image classifier on the 45–47 GB raw image archive is therefore not a proportionate next step in this environment.

The real-data analysis remains blocked until one of the following is supplied:

1. a leakage-free pretrained checkpoint with full provenance and full-probability inference; or
2. a GPU-capable run that trains and freezes a classifier using only the 29 proper-training experiments and four model-selection experiments above.

The downloaded embeddings do not remove this blocker because their representation-training provenance is undocumented in the accompanying archive.
