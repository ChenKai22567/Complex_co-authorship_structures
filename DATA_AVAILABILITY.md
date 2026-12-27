# Data and results

Download the three archives and `SHA256SUMS.txt` from [Release v0.1.0](https://github.com/ChenKai22567/Complex_co-authorship_structures/releases/tag/v0.1.0). Verify the files against the [manifest](reproducibility/metadata/release_manifest.csv) with `python tools/validate_repository.py --release-dir release_assets`.

| Archive | Contents |
| --- | --- |
| network-community-data | Web of Science records, author disambiguation, co-authorship networks, network metrics and community analysis |
| analysis-results | Robustness, fractal scaling, core–periphery analysis and valued ERGM estimates |
| figures-jpg | Study figures in JPEG format |

Extract the archives at the repository root, keeping existing files. The [model inputs](reproducibility/data/08_ergm/selected) and [estimates](reproducibility/results/08_ergm/selected) are also available in the repository.

The bibliographic and author records include names, addresses and affiliations. See [data rights](LICENSE-DATA) before reuse.
