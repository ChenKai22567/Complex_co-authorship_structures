# ERGM inputs

`full_count.csv` records positive ties. All other pairs have zero weight. `dyads.rds` holds seven covariates for 1,330,896 pairs. Pair i < j occupies row (j−1)(j−2)/2 + i, indexed from 1. `initial_values.rds` contains model starting values.

`vertices.csv` maps backbone authors to the Newman context graph in `context.csv`. `authorship.csv` links authors to papers, citation percentiles and authorship flags. `categories.csv` gives category sets. `token_counts.rds` and `vocabulary.csv` index 7,505 papers and 8,690 stems. The tokenizer uses `stopwords_en.txt`.

## Covariates

Exclude joint papers for impactgap, topicsim, catbreadth and leadshare. Impute missing topicsim and catbreadth values by their available dyad means. Standardize across all pairs except for strhole.

| Term | Construction |
|---|---|
| impactgap | Absolute difference in mean citation percentiles. Use 0.5 for an author with no remaining papers. |
| pubcount | Mean log(1 + publication count), including joint and solo papers. |
| strhole | Sum of endpoint scores. Standardize negative log Burt constraint across eligible authors (degree ≥ 2 and finite positive constraint). Assign zero to others. |
| topicsim | Cosine of author TF–IDF vectors with TF = 1 + log(count) for positive counts and IDF = 1 + log(7506/(document frequency + 1)). |
| catbreadth | Mean log count of distinct category sets. |
| tiespan | Mean longest span with a different partner, counting both end years and gaps. Use zero without another partner. |
| leadshare | Mean logit of (lead + 0.5)/(total + 1), counting each solo, first or corresponding authorship once. |
