
## Train and run the CNN (Windows Command Prompt)

PlantVillage is the training dataset used for this project: around 54,000 labelled leaf images in 38 plant/disease categories. The model accepts only categories represented in this dataset. The images are commonly photographed on plain backgrounds, so performance on real outdoor photos may be lower. Dataset source: https://github.com/spMohanty/PlantVillage-Dataset

From this folder, run:

```cmd
py -3.10 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
git clone --depth 1 https://github.com/spMohanty/PlantVillage-Dataset.git data\PlantVillage-Dataset
python train.py --data data\PlantVillage-Dataset\raw\color --epochs 6 --max-images-per-class 150
python server.py
```

Then open http://127.0.0.1:5000. By default the trainer uses up to 150 unique images per class and skips damaged images in that subset, to make a CPU run practical. Use `--max-images-per-class 0` to train on all images and `--epochs 20` for a longer run. Training creates `artifacts/leaflens_cnn.keras`, `labels.json`, the exact-image grouped split manifest, and held-out test metrics. If `git` is unavailable, download the repository ZIP from GitHub, extract it under `data\PlantVillage-Dataset`, and run the same training command.

The split groups byte-identical image files before making per-class 70/15/15 train, validation, and test sets. This reduces leakage from exact duplicate files, but it does not rule out near-duplicate photographs. Review the saved test metrics before relying on a result. The app abstains below a 55% top-class score, but that threshold is a demo default, not a clinical or agricultural safety guarantee.
