# Counting people in crowded images with P2PNet

In this Advanced Machine Learning group project, we tested whether a model could count people more accurately in crowded photos by combining close-up detail with context from a wider area. This matters when people overlap or when heads near the back of a scene appear much smaller.

## What we tested

P2PNet predicts a point for each person it detects. The number of points gives the estimated crowd size. We compared three versions on ShanghaiTech Part A:

- **P2PNet baseline** as the starting point.
- **P2PNet + multi-scale feature fusion (MSFF)** to combine details captured at different scales.
- **P2PNet + MSFF + squeeze-and-excitation (SE)** to let the model give more weight to useful features after combining them.

## What we found

**Feature fusion alone slightly increased counting error. Adding channel attention reduced it by about one person per image compared with our baseline.**

| Model | Best epoch | Mean absolute error ↓ |
| --- | ---: | ---: |
| P2PNet baseline | 69 | 64.1538 |
| P2PNet + MSFF | 98 | 64.2198 |
| P2PNet + MSFF + SE | 75 | **63.1044** |

Mean absolute error (MAE) is the average difference between the predicted count and the annotated count, regardless of whether the model counted too many or too few. The combined model lowered MAE by **1.05 people per image**, about **1.6%** relative to the group baseline.

The source is Table 3 of our group report. The report picked each model’s best epoch using test-set MAE, so the table shows the best observed test scores from those runs. We tested channel attention together with feature fusion, so the comparison leaves open how channel attention would perform on its own.

## My contribution

I helped write the group report, focusing on the introduction, problem statement, and project objectives. The experiments and results were produced by the group as part of AIT301 Advanced Machine Learning at Xiamen University Malaysia.

## Reproduction status

The baseline code is available locally. Reproducing the full comparison still requires the two modified model implementations, their matching checkpoints, and the evaluation logs. The report also lists a second error measure labeled “MSE.” The recovered baseline evaluator takes the square root, so this README uses MAE for the comparison while the metric implementation for the modified models is unverified.

[Original P2PNet implementation](https://github.com/TencentYoutuResearch/CrowdCounting-P2PNet)
