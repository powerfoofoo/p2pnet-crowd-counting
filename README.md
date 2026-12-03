# Counting people in crowded images with P2PNet

In this Advanced Machine Learning group project, we tested whether a model could count people more accurately in crowded photos by combining close-up detail with context from a wider area. This matters when people overlap or when heads near the back of a scene appear much smaller.

## What we tested

P2PNet predicts a point for each person it detects. The number of points gives the estimated crowd size. We compared three versions on ShanghaiTech Part A:

- **P2PNet baseline** as the starting point.
- **P2PNet + multi-scale feature fusion (MSFF)** to combine details captured at different scales.
- **P2PNet + MSFF + squeeze-and-excitation (SE)** to let the model give more weight to useful features after combining them.

## What we found

**Feature fusion alone slightly increased counting error. Adding channel attention reduced it by about one person per image compared with our baseline.**

| Model | Best epoch | MAE ↓ | RMSE ↓ |
| --- | ---: | ---: | ---: |
| P2PNet baseline | 69 | 64.1538 | 101.9132 |
| P2PNet + MSFF | 98 | 64.2198 | 102.8065 |
| P2PNet + MSFF + SE | 75 | **63.1044** | **101.2800** |

Mean absolute error (MAE) is the average difference between the predicted count and the annotated count, regardless of whether the model counted too many or too few. The combined model lowered MAE by **1.05 people per image**, about **1.6%** relative to the group baseline.

The scores in Table 3 of our group report match the saved evaluation logs for all three runs. RMSE gives more weight to large counting errors. The report and logs label it “MSE,” but the training evaluator takes the square root. The report picked each model’s best epoch using test-set MAE, so the table shows the best observed test scores from those runs. We tested channel attention together with feature fusion, so the comparison leaves open how channel attention would perform on its own.

## Project demo

The 69-second recording shows the crowd-counting dashboard loading an image, running a model, and displaying the estimated count and the predicted points on the photo.

[Watch the P2PNet crowd-counting demo](https://drive.google.com/file/d/1ItWAdSB-kfsGQb2aXyi_XKvJ0nQ5pSfc/view)

## Reproduction status

The group archive contains all three model implementations, trained checkpoints, evaluation scripts, and per-epoch logs. The checkpoint contents match the archive’s labels: baseline, feature fusion alone, and feature fusion with channel attention. The numbers above were checked against the saved logs. A fresh training or evaluation run has yet to be completed.

[Original P2PNet implementation](https://github.com/TencentYoutuResearch/CrowdCounting-P2PNet)
