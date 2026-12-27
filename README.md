# Complex Co-authorship Structures in Library and Information Science

[简体中文](README.zh-CN.md) · [Data and results](DATA_AVAILABILITY.md) · [Citation](CITATION.cff)

This study uses Web of Science records from 2006 to 2025 to examine how collaboration in library and information science evolved across authors, research communities and the field as a whole.

| Analysis | Methods |
| --- | --- |
| Network construction | [Disambiguate authors](reproducibility/code/01_data_preparation) and [construct the Overall, Active and Backbone networks](reproducibility/code/02_network_construction). |
| Evolution | Measure [network growth and connectivity](reproducibility/code/03_network_metrics) and track [research communities](reproducibility/code/04_community_analysis). |
| Structure and resilience | Assess [robustness to node and edge removal](reproducibility/code/05_node_importance_robustness), [fractal scaling](reproducibility/code/06_fractal_analysis) and [core–periphery roles](reproducibility/code/07_hierarchy_core_periphery). |
| Collaboration ties | Use [four valued ERGMs](reproducibility/code/08_ergm) to relate network structure and author characteristics to tie presence and joint-publication counts. |

[Algorithm catalog](reproducibility/metadata/algorithm_catalog.csv) · [Plotting code and figures](visualizations) · [Dependencies](environment) · [Validation](tools/validate_repository.py)

[MIT + NO CLAUDE (MITNC-1.0)](LICENSE) · [Data rights](LICENSE-DATA)
