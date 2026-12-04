# MCU - Animal Trap

A small field camera has to decide which photos to save. We compared four CNN designs on Snapshot Karoo to see how many animal images we could keep while saving at most 5% of empty images. Our target allowed 64 KiB of flash, 64 KiB of SRAM and 100 ms per image.

**Start with the [four-page report](report/Final_Report.pdf), then open the [final notebook with saved outputs](Final_Evaluation.ipynb).** The [team presentation](https://liantsoarandria0803.github.io/CameraTrapproject/) gives the short version. The report and notebook can be read without running code or signing in to Drive.

## What would we test on the board?

The official test contains 933 animal images and 1,840 empty images. Each model used a threshold set on validation. The test limit permits up to 92 empty frames.

| Model and input | Quantisation | Animals kept | Empties kept | Estimated MCU time |
| --- | --- | ---: | ---: | ---: |
| Standard CNN, grayscale 32 × 32 | INT8 PTQ | 854 (91.53%) | 98 (5.33%) | 4.06 ms |
| Wide depthwise CNN, RGB 32 × 32 | INT8 PTQ | 844 (90.46%) | 77 (4.18%) | 4.83 ms |
| Slim MobileNetV2, grayscale 64 × 64 | W7/A8 QAT | 871 (93.35%) | 87 (4.73%) | 58.70 ms |

**Wide is our first choice for a board test.** Its INT8 weights take 8,082 bytes. Slim keeps 27 more animal images while staying under the empty-image limit. Its packed weights, biases and estimated quantisation metadata leave only 398 bytes of flash before firmware. We measured inference time on host CPUs with ONNX Runtime. MCU time is estimated at 50 million MACs per second.

[Final test counts and memory estimates](results/current_fixed_threshold_results.csv) · [Measured host CPU timings](results/current_host_timing.csv)

## Models and experiment files

| What you need | Where to find it |
| --- | --- |
| Run Wide or Slim with ONNX Runtime | [Wide INT8, seed 2](models/depthwise_separable_cnn_wide__resize_32__seed2_int8.onnx) · [Slim W7/A8 QAT, seed 2](models/slim_W7A8_QAT.onnx) |
| Inspect Slim's packed weight and bias payload | [58,706-byte binary](models/slim_W7A8_QAT_weight_bias.bin). The ONNX graph uses an eight-bit container for its seven-bit codes. |
| Replay the standard baseline | [Kaggle v4 outputs](https://www.kaggle.com/code/liantsoarandria/preprocessing-and-architecture-analysis/versions/4). The optional replay cell in section 3.4 downloads the exact graph and checks it against the [saved fingerprint and threshold](measurements/baseline_ort.csv). |
| Compare Tiny, Slim, PTQ and QAT | [Eight ORT result rows](measurements/mobilenet_ort.csv), including the original PTQ exports and the matched PTQ/QAT pairs |
| Find FP32 checkpoints, earlier variants and other exports | [Final models and results on Drive](https://drive.google.com/drive/folders/1N-jbgj7znHBrOCCGnlS8KetCEyyKnZRw). Open `Karoo_INT8_evidence.zip` for the CNN replay files or `karoo_final_all.zip` for the MobileNet experiments. |

## Reproduce the comparison

1. Download or clone the whole repository. From its root, install the Python packages with `python -m pip install -r requirements.txt`.
2. Run `jupyter lab Final_Evaluation.ipynb` and execute the notebook in order. The comparison reads the files in `measurements/` and writes the figures and final tables to `results/`. The hardware profiling cell downloads the course code at a pinned Git commit and requires Git and internet access.
3. Leave `RETRAIN_RGB` and `REPLAY_BASELINE_V4` set to `False` to reproduce the reported comparisons without training or downloading the image dataset. To repeat training or per-image inference, follow the optional cells and the experiment notebooks below. The original [executed team notebook on Colab](https://colab.research.google.com/drive/1rz4WyNy8X2w_fcA_ELa_ndTtz54-9N6M) also remains available.

The two CSVs beginning with `current_` in `results/` are the final comparison. The input files in `measurements/` also contain historical checkpoints, including a pooled baseline. The final baseline uses direct resizing to 32 × 32 from Kaggle v4.

## Team experiments

| Contributor | Question studied | Notebook and supporting material |
| --- | --- | --- |
| Liantsoa Rantoniaina Randrianasimbolarivelo | How do input preprocessing and CNN design affect recall across training seeds? | [Standard and wide depthwise CNN experiments, Kaggle v4](https://www.kaggle.com/code/liantsoarandria/preprocessing-and-architecture-analysis/versions/4) |
| Nzisa Muthini Cate | How does reducing image resolution change compute cost and animal recall for standard and depthwise CNNs? | [Resolution and PTQ experiments](https://colab.research.google.com/drive/17SpppULhVF5RapjWc4J6wcGZjqNeVj94) · [Findings](https://docs.google.com/document/d/1vub1RY6gzSfBKyHBCUE1Mbou7SZx1eFuNCi4HVuAI_I/edit) |
| Mamilalao Sitraka Nadia Ralaikoto | How do Tiny and Slim MobileNetV2 compare on the official split and at unseen camera sites? | [Architecture and compression notebook](https://drive.google.com/open?id=1eCSG313HYMPWIlK8ttMqN7SussRU-Xuf) · [Checkpoints and experiments](https://drive.google.com/drive/folders/1tMeglCnFIOFK0JShR0x-c2d1HzOCJO_V) |
| Brummel Duasenge Mayano | When does QAT improve on PTQ, and which exported model meets the camera's constraints? | [Matched Tiny and Slim PTQ/QAT](https://colab.research.google.com/drive/1DlhG2OYBVjLTQreNZ0LHseyemjFQTV9q) · [Earlier quantisation and MCU evaluation](https://colab.research.google.com/drive/1PhCMwTvkCUXgaIjxCNnsuhmeyBYM2usS) · [Integrated comparison](Final_Evaluation.ipynb) |

[Course capstone and data loader](https://github.com/SagarA17/aims-fastml-labs/tree/72b2dd233d60565eb3fcb2dab3a144ac11c94e51/capstone) · [Snapshot Karoo dataset](https://lila.science/datasets/snapshot-karoo)
