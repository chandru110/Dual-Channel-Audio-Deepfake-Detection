# Dual-Channel-Audio-Deepfake-Detection

This code is modified from [MarHershey's Repository](https://github.com/MarkHershey/AudioDeepFakeDetection.git). 

## Set up Environment

```bash
# Python virtual enviroment
conda create -n AudioDetection python=3.8

# Install required
pip install -r requirements.txt
```


## Set up Dataset

You may download the datasets from following URLs:

- ASVspoof 2019 : [Link](https://www.asvspoof.org/index2019.html)
- FakeAVCeleb : [Link](https://sites.google.com/view/fakeavcelebdash-lab/)
- SPC(Self Colleted) : Not published (The information about the SPC data can be found in the Info of SPC dataset.xlsx file.)

After downloading dataset, you may set them under `Data/train` and `Data/test`. Dataset folder should look like:

```
Data
├── train
│   ├── real
│   │   └── real wavs
│   └── fake
│       └── fake wavs
└── test
    ├── real
    │   └── real wavs
    └── fake
        └── fake wavs
```


## Training

Use the [`train.py`](train.py) to train the model.

```
usage: train.py [--train_dir TRAIN_DIR] [--test_dir TEST_DIR] [--batch_size BATCH_SIZE] [--epochs EPOCHS]
                [--seed SEED] [--feature_classname {wave,lfcc,mfcc}] [--model_classname {WaveRNN, TSSD, RawNet, MLP, ShallowCNN, LCNN}]
                [--device DEVICE] [--deterministic] [--restore] [--eval_only] [--channel {True, False}] [--model_len {1,3,6,10,30}] 
                [--amount_of_use AMOUNT_OF_USE]

optional parser argument:
--train_dir, --train     Directory containing train data. (default: 'data/train')
--test_dir , --test      Directory containing test data. (default: 'data/test')
--batch_size             Batch_size. (default: 64)
--epochs                 Number of maximum epochs to train. (default: 50)
--seed                   Random seed. (default: 1234)
--feature_classname      Feature classname. (default: 'lfcc')
--modle_classname        Model classname. (default: 'ShallowCNN')
--device                 Device to use. (default: 'cuda' if possible)
--deterministic          Whether to use deterministic training (default: True)
--restore                Whether to restore from checkpoint
--eval_only              Whether to evaluate only
--channel                Original sound or D/R 2ch(True: Dual channel, False: single channel)
--model_len              length of model in train(30/10/6/3/1) (default: 6)
--amount_of_use          Only some of the sample are used (default: 160)
```

### Label
You should prepare label.txt for label of your dataset. or you can modify `load_directory_split_train_test` in `Dataloader.py` fitting on your datasets. 

### Run
Example:

To train the model `ShallowCNN` with `lfcc` feature for dual channel,
you can run the following command:
```
python train.py --train_dir data/train --batch_size 64 --epoch 50 --feature_classname lfcc --model_classname ShallowCNN --channel True
```

Please use inline environment variable `CUDA_VISIBLE_DEVICES` to specify the GPU deivce(s) to use. For example:
```
CUDA_VISIBLE_DEVICE=0 python train.py
```


## Evaluation


After Training, the best model and best predictions will be saved in th `saved` directory. Go to the directory `saved` to see the evaluation results

To evaluate on the test set using trained model, you can run the following command:
```
python train.py --test_dir data/test --feature_classname lfcc --model_classname ShallowCNN --restore --eval_only --channel True
```

Run the following command to compute the evaluation results based on saved predictions and labels:
```
python metrics.py
```


## ADSR-Aware Dual-Channel Pipeline (New)

This repository now includes a standalone pipeline under `pipeline/` that follows the full ADSR-aware flow:

- dataset standardization (`16kHz`, mono, wav)
- preprocessing (normalize, trim silence, 3-second segmentation)
- dual-channel feature extraction (direct + reverb spectral features and ADSR via Hilbert)
- fusion-ready CNN + BiLSTM classifier
- inference script

### Label convention

- `real = 0`
- `fake = 1`

### 1) Dataset standardization + metadata

Use one `--dataset_spec` per source in format:
`source_name|input_root|split|label`

Example:

```bash
python -m pipeline.data_prep \
  --dataset_spec "librispeech|data/raw/LibriSpeech|train|0" \
  --dataset_spec "voxceleb|data/raw/VoxCeleb|test|0" \
  --dataset_spec "asvspoof2019|data/raw/ASVspoof2019|train|1" \
  --dataset_spec "asvspoof2021|data/raw/ASVspoof2021|test|1" \
  --output_root data/processed \
  --metadata_csv data/processed/metadata.csv
```

### 2) Train ADSR-aware model

Input data root must contain paired files named `*_d.wav` and `*_r.wav`.

```bash
python -m pipeline.train_adsr_fusion \
  --data_root data/processed/train \
  --epochs 20 \
  --batch_size 16 \
  --fusion concat \
  --save_path saved/adsr_fusion_best.pt
```

### 3) Inference

```bash
python -m pipeline.inference \
  --checkpoint saved/adsr_fusion_best.pt \
  --direct_audio sample_d.wav \
  --reverb_audio sample_r.wav
```

Single mixed-audio mode (automatically runs DPTNet separation):

```bash
python -m pipeline.inference \
  --checkpoint saved/adsr_fusion_best.pt \
  --mixed_audio sample.wav \
  --work_dir tmp/separation
```

### 4) Evaluate with AUC and EER

```bash
python -m pipeline.evaluate_adsr_fusion \
  --checkpoint saved/adsr_fusion_best.pt \
  --data_root data/processed/test \
  --batch_size 8
```

### 5) FastAPI inference endpoint

Start API:

```bash
uvicorn pipeline.api:app --host 0.0.0.0 --port 8000
```

Call API:

```bash
curl -X POST "http://localhost:8000/predict?threshold=0.5" \
  -F "audio=@sample.wav"
```

