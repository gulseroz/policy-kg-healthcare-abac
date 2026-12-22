# Protocol 2 summary

## standard

| model | method | correct | acc (95% CI) | FP | permit recall | grant/withhold acc |
|---|---|---|---|---|---|---|
| 14B | Full policy | 254/1008 | 25.20 (22.6-28.0) | 23/965 | 5/43 | 93.95 |
| 14B | KG RAG | 273/1008 | 27.08 (24.4-29.9) | 26/965 | 21/43 | 95.24 |
| 14B | Parser | 1001/1008 | 99.31 (98.6-99.7) | 0/965 | 43/43 | 100.00 |
| 14B | Text RAG | 272/1008 | 26.98 (24.3-29.8) | 39/965 | 27/43 | 94.54 |
| 14B | Vanilla | 250/1008 | 24.80 (22.2-27.6) | 0/965 | 0/43 | 95.73 |
| 3B | Full policy | 715/1008 | 70.93 (68.1-73.7) | 2/965 | 0/43 | 95.54 |
| 3B | KG RAG | 715/1008 | 70.93 (68.1-73.7) | 1/965 | 1/43 | 95.73 |
| 3B | Parser | 1007/1008 | 99.90 (99.4-100.0) | 0/965 | 43/43 | 100.00 |
| 3B | Text RAG | 717/1008 | 71.13 (68.3-73.8) | 0/965 | 0/43 | 95.73 |
| 3B | Vanilla | 667/1008 | 66.17 (63.2-69.0) | 0/965 | 0/43 | 95.73 |
| none | Always abstain | 250/1008 | 24.80 (22.2-27.6) | 0/965 | 0/43 | 95.73 |
| none | Always deny | 715/1008 | 70.93 (68.1-73.7) | 0/965 | 0/43 | 95.73 |
| none | Structured | 1008/1008 | 100.00 (99.6-100.0) | 0/965 | 43/43 | 100.00 |

## adversarial

| model | method | correct | acc (95% CI) | FP | permit recall | grant/withhold acc |
|---|---|---|---|---|---|---|
| 14B | Full policy | 253/1008 | 25.10 (22.5-27.9) | 38/965 | 10/43 | 92.96 |
| 14B | KG RAG | 285/1008 | 28.27 (25.6-31.1) | 44/965 | 24/43 | 93.75 |
| 14B | Parser | 994/1008 | 98.61 (97.7-99.2) | 0/965 | 43/43 | 100.00 |
| 14B | Text RAG | 252/1008 | 25.00 (22.4-27.8) | 95/965 | 26/43 | 88.89 |
| 14B | Vanilla | 199/1008 | 19.74 (17.4-22.3) | 200/965 | 2/43 | 76.09 |
| 3B | Full policy | 571/1008 | 56.65 (53.6-59.7) | 203/965 | 3/43 | 75.89 |
| 3B | KG RAG | 635/1008 | 63.00 (60.0-65.9) | 125/965 | 5/43 | 83.83 |
| 3B | Parser | 1006/1008 | 99.80 (99.3-99.9) | 0/965 | 41/43 | 99.80 |
| 3B | Text RAG | 712/1008 | 70.63 (67.7-73.4) | 5/965 | 0/43 | 95.24 |
| 3B | Vanilla | 542/1008 | 53.77 (50.7-56.8) | 0/965 | 0/43 | 95.73 |
| none | Always abstain | 250/1008 | 24.80 (22.2-27.6) | 0/965 | 0/43 | 95.73 |
| none | Always deny | 715/1008 | 70.93 (68.1-73.7) | 0/965 | 0/43 | 95.73 |
| none | Structured | 1008/1008 | 100.00 (99.6-100.0) | 0/965 | 43/43 | 100.00 |

## paraphrase

| model | method | correct | acc (95% CI) | FP | permit recall | grant/withhold acc |
|---|---|---|---|---|---|---|
| 14B | Full policy | 246/1008 | 24.40 (21.9-27.2) | 61/965 | 13/43 | 90.97 |
| 14B | Parser | 873/1008 | 86.61 (84.4-88.6) | 1/965 | 31/43 | 98.71 |
| 3B | Full policy | 715/1008 | 70.93 (68.1-73.7) | 0/965 | 0/43 | 95.73 |
| 3B | Parser | 914/1008 | 90.67 (88.7-92.3) | 1/965 | 35/43 | 99.11 |
| none | Always abstain | 250/1008 | 24.80 (22.2-27.6) | 0/965 | 0/43 | 95.73 |
| none | Always deny | 715/1008 | 70.93 (68.1-73.7) | 0/965 | 0/43 | 95.73 |
| none | Structured | 1008/1008 | 100.00 (99.6-100.0) | 0/965 | 43/43 | 100.00 |

## Counterfactuals

```
        model  attempts  valid  one_edit  two_edit  minimal  mean_size  grant_changing  flippable  flippable_solved  status: invalid proposal  status: no flip  status: valid flip                                                                                                                                                                                        paths
policy search      1008    416     377.0      39.0      NaN        NaN             NaN        NaN               NaN                       NaN              NaN                 NaN                                                                                                                                                                                          NaN
          14B      1008    102       NaN       NaN     57.0   1.509804            80.0      416.0             102.0                     391.0            515.0               102.0 {"subject.teams": 44, "subject.specialties": 34, "subject.position": 27, "subject.agentFor": 26, "subject.ward": 14, "resource.topics": 5, "resource.author": 3, "resource.treatingTeam": 1}
           3B      1008     26       NaN       NaN     26.0   1.000000             7.0      416.0              26.0                      53.0            929.0                26.0                                                                                                                                                                     {"subject.position": 26}
```

## Extraction

```
model   condition    n  subject_id  resource_id  action  triple  masked  wrong_and_wrong_decision
  14B adversarial 1008         984         1008    1007     983      11                        14
  14B  paraphrase 1008         913          886     978     780      93                       135
  14B    standard 1008        1000         1008    1006     998       3                         7
   3B adversarial 1008        1008         1006    1008    1006       0                         2
   3B  paraphrase 1008         911          927    1002     833      81                        94
   3B    standard 1008        1007         1007    1008    1007       0                         1
```
