# Baldness Detector (VGG16 + Keras + OpenCV)

This project classifies **bald vs. non-bald** using transfer learning (VGG16), with:
- Data augmentation
- Class-weighting for imbalance
- Early stopping + LR schedule
- Metrics: Accuracy, Precision, Recall, AUC
- Confusion matrix & classification report
- Grad-CAM visual explanations
- Streamlit app for inference

## 1) Dataset layout
Place images in this structure (minimum):
```
dataset/
  bald/
    img1.jpg
    ...
  non_bald/
    img2.jpg
    ...
```
The training script will split into train/val automatically with `--val_split` (default 0.2).  
Optionally, add a **test** folder for a final holdout test set:
```
testset/
  bald/
  non_bald/
```

## 2) Create & activate env
```
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

## 3) Train
```
python train.py --data_dir dataset --val_split 0.2 --epochs 15 --batch_size 32 --img_size 224 224
```
Model & artifacts:
- `models/vgg16_baldness.h5`
- `reports/history.csv`
- `reports/classification_report.csv`
- `reports/confusion_matrix.png`

## 4) (Optional) Fine-tune top VGG16 layers
```
python train.py --data_dir dataset --fine_tune 8 --epochs 10
```

## 5) Evaluate on test set (optional)
```
python infer.py --model models/vgg16_baldness.h5 --data_dir testset --report_path reports/test_report.csv
```

## 6) Single image inference + Grad-CAM overlay
```
python infer.py --model models/vgg16_baldness.h5 --image path/to/image.jpg --save_overlay overlay.png
```

## 7) Run Streamlit app
```
streamlit run app.py
```
Upload an image and see prediction + Grad-CAM heatmap.