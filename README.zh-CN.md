# 图书情报学合著网络的复杂结构及其演化

[English](README.md) · [数据与结果](DATA_AVAILABILITY.md) · [引用信息](CITATION.cff)

本研究基于 2006 至 2025 年 Web of Science 收录的图书情报学文献，从作者、研究社群和学科整体三个层面考察科研合作结构的形成与演化。

| 研究内容 | 分析方法 |
| --- | --- |
| 网络构建 | [作者消歧与数据整理](reproducibility/code/01_data_preparation)，[构建总体网络、活跃网络和骨干网络](reproducibility/code/02_network_construction)。 |
| 网络演化 | 测度[网络增长与连通性](reproducibility/code/03_network_metrics)，追踪[研究社群的演化](reproducibility/code/04_community_analysis)。 |
| 结构与鲁棒性 | 评估[节点和边移除对网络的影响](reproducibility/code/05_node_importance_robustness)，分析[分形特征](reproducibility/code/06_fractal_analysis)及[核心—边缘结构与作者角色](reproducibility/code/07_hierarchy_core_periphery)。 |
| 合作关系 | 用[四个赋值指数随机图模型（ERGM）](reproducibility/code/08_ergm)分析网络结构和作者特征与作者间是否合作、共同发文次数的关联。 |

[算法清单](reproducibility/metadata/algorithm_catalog.csv) · [绘图代码与图表](visualizations) · [运行环境](environment) · [复现校验](tools/validate_repository.py)

[MIT + NO CLAUDE（MITNC-1.0）](LICENSE) · [数据授权范围](LICENSE-DATA)
