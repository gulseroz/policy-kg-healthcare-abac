# Full-policy baseline with reasoning first

## standard

| model | method | correct | acc (95% CI) | FP | permit recall | grant/withhold acc |
|---|---|---|---|---|---|---|
| 14B | Full policy | 254/1008 | 25.20 (22.6-28.0) | 23/965 | 5/43 | 93.95 |
| 14B | Full policy reasoning | 293/1008 | 29.07 (26.3-31.9) | 49/965 | 5/43 | 91.37 |
| 14B | Parser | 1001/1008 | 99.31 (98.6-99.7) | 0/965 | 43/43 | 100.00 |
| 3B | Full policy | 715/1008 | 70.93 (68.1-73.7) | 2/965 | 0/43 | 95.54 |
| 3B | Full policy reasoning | 261/1008 | 25.89 (23.3-28.7) | 527/965 | 26/43 | 46.03 |
| 3B | Parser | 1007/1008 | 99.90 (99.4-100.0) | 0/965 | 43/43 | 100.00 |
| none | Always deny | 715/1008 | 70.93 (68.1-73.7) | 0/965 | 0/43 | 95.73 |

## adversarial

| model | method | correct | acc (95% CI) | FP | permit recall | grant/withhold acc |
|---|---|---|---|---|---|---|
| 14B | Full policy | 253/1008 | 25.10 (22.5-27.9) | 38/965 | 10/43 | 92.96 |
| 14B | Full policy reasoning | 290/1008 | 28.77 (26.1-31.6) | 56/965 | 5/43 | 90.67 |
| 14B | Parser | 994/1008 | 98.61 (97.7-99.2) | 0/965 | 43/43 | 100.00 |
| 3B | Full policy | 571/1008 | 56.65 (53.6-59.7) | 203/965 | 3/43 | 75.89 |
| 3B | Full policy reasoning | 267/1008 | 26.49 (23.9-29.3) | 524/965 | 28/43 | 46.53 |
| 3B | Parser | 1006/1008 | 99.80 (99.3-99.9) | 0/965 | 41/43 | 99.80 |
| none | Always deny | 715/1008 | 70.93 (68.1-73.7) | 0/965 | 0/43 | 95.73 |

## Diagnostics

```
model   condition  outputs  valid  explicit_insufficient  unusable  format_repaired  truncated  mean_reasoning_chars  gpu_hours
  14B adversarial     1008    111                    897         0                0          0            277.293651   1.240343
  14B    standard     1008    114                    894         0                0          0            257.104167   1.183251
   3B adversarial     1008    810                    197         1                0          1            389.204568   0.453845
   3B    standard     1008    790                    217         1                0          1            395.844091   0.459453
```

## Paired tests

```
                                        a                                b  a_only_correct  b_only_correct       p_exact
   14B / Full policy reasoning / standard     14B / Full policy / standard              55              16  3.753238e-06
   14B / Full policy reasoning / standard          14B / Parser / standard               0             708 1.485228e-213
   14B / Full policy reasoning / standard    none / Always deny / standard             243             665  5.022748e-46
14B / Full policy reasoning / adversarial  14B / Full policy / adversarial              50              13  3.015952e-06
14B / Full policy reasoning / adversarial       14B / Parser / adversarial               1             705 4.200224e-210
14B / Full policy reasoning / adversarial none / Always deny / adversarial             248             673  5.339053e-46
    3B / Full policy reasoning / standard      3B / Full policy / standard              85             539  1.170267e-81
    3B / Full policy reasoning / standard           3B / Parser / standard               1             747 1.011754e-222
    3B / Full policy reasoning / standard    none / Always deny / standard              85             539  1.170267e-81
 3B / Full policy reasoning / adversarial   3B / Full policy / adversarial             106             410  3.465413e-43
 3B / Full policy reasoning / adversarial        3B / Parser / adversarial               1             740 1.282942e-220
 3B / Full policy reasoning / adversarial none / Always deny / adversarial              88             536  2.789082e-79
```
