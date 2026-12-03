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

The 69-second recording shows the group’s Streamlit crowd-counting dashboard loading an image, running a model, and displaying the estimated count and the predicted points on the photo.

[Watch the P2PNet crowd-counting demo](https://drive.google.com/file/d/1ItWAdSB-kfsGQb2aXyi_XKvJ0nQ5pSfc/view)

## Code and results

- [Models](models/) contains the P2PNet baseline and the group’s two variants. [MSFF alone](models/p2pnet3.py) combines features across scales, while [MSFF with channel attention](models/p2pnet2.py) adds squeeze-and-excitation.
- [Experiment scripts](project_scripts/) prepare the data and compare the models’ saved scores. [Per-epoch results](logs/metrics_report/) contain the three numeric logs behind the table.
- [Inference script](run_test.py) runs a single image from the command line. The Streamlit dashboard is shown in the video, and its application source is absent from this archive.

## Run the command-line demo

Install the dependencies in a Python environment, then provide a local checkpoint, an image, and its point annotation file.

```bash
python -m pip install -r requirements.txt
python run_test.py --weight_path "weights/best_mae3.pth" --img_path "demo/image.jpg" --gt_path "demo/points.txt"
```

The script detects which model variant to use from the checkpoint. The public repository contains source code and numeric logs. It does not bundle the checkpoints, dataset images, annotations, or group report. The table was verified against the saved logs, and a fresh evaluation run is still pending.

The project builds on the [original P2PNet implementation](https://github.com/TencentYoutuResearch/CrowdCounting-P2PNet). The upstream [license and notices](LICENSE) are included.
