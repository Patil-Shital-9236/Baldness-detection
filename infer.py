# infer.py
import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
import cv2
from sklearn.metrics import classification_report, confusion_matrix
import csv
from gradcam import build_gradcam_model, make_gradcam_heatmap, overlay_gradcam_on_image

def load_image_cv2(path, img_size=(224,224)):
    """Load image and resize to model input size"""
    bgr = cv2.imread(path)
    if bgr is None:
        raise ValueError(f"Could not read image: {path}")
    bgr = cv2.resize(bgr, img_size)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    arr = rgb.astype("float32") / 255.0  # normalize 0-1
    return bgr, np.expand_dims(arr, axis=0)

def predict_single(model_path, image_path, threshold=0.5, save_overlay=None):
    """Predict a single image and optionally save Grad-CAM overlay"""
    model = keras.models.load_model(model_path)
    bgr, arr = load_image_cv2(image_path, img_size=(model.input_shape[1], model.input_shape[2]))
    prob = float(model.predict(arr, verbose=0).ravel()[0])
    label = "Bald" if prob >= threshold else "Non-bald"
    result = {"image": image_path, "prob_bald": prob, "pred_label": label}

    if save_overlay:
        grad_model = build_gradcam_model(model)
        heatmap = make_gradcam_heatmap(arr, grad_model)
        overlay = overlay_gradcam_on_image(bgr, heatmap)
        cv2.imwrite(save_overlay, overlay)
        result["gradcam_saved"] = save_overlay
    return result

def evaluate_dir(model_path, data_dir, report_path=None):
    """Evaluate all images in dataset folder (class-wise subfolders)"""
    model = keras.models.load_model(model_path)
    classes = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
    y_true, y_prob = [], []

    for idx, cls in enumerate(classes):
        folder = os.path.join(data_dir, cls)
        for fname in os.listdir(folder):
            fpath = os.path.join(folder, fname)
            try:
                _, arr = load_image_cv2(fpath, img_size=(model.input_shape[1], model.input_shape[2]))
                prob = float(model.predict(arr, verbose=0).ravel()[0])
                y_prob.append(prob)
                y_true.append(idx)
            except Exception as e:
                print("Skipping", fpath, "->", e)

    y_pred = (np.array(y_prob) >= 0.5).astype(int)
    report = classification_report(y_true, y_pred, target_names=classes, output_dict=True)

    if report_path:
        with open(report_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["class","precision","recall","f1-score","support"])
            for cls in classes + ["accuracy","macro avg","weighted avg"]:
                row = [cls]
                if cls == "accuracy":
                    row += ["", "", report["accuracy"], sum([report[c]["support"] for c in classes])]
                else:
                    row += [report[cls]["precision"], report[cls]["recall"], report[cls]["f1-score"], report[cls]["support"]]
                writer.writerow(row)

    cm = confusion_matrix(y_true, y_pred)
    return report, cm

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--image", type=str, help="Path to single image for prediction")
    parser.add_argument("--save_overlay", type=str, help="Path to save Grad-CAM overlay for single image")
    parser.add_argument("--data_dir", type=str, help="Path to dataset directory for bulk evaluation")
    parser.add_argument("--report_path", type=str, help="Where to save CSV report for bulk evaluation")
    args = parser.parse_args()

    if args.image:
        res = predict_single(args.model, args.image, save_overlay=args.save_overlay)
        print(res)
    elif args.data_dir:
        report, cm = evaluate_dir(args.model, args.data_dir, report_path=args.report_path)
        print("Classification report:", report)
        print("Confusion matrix:\n", cm)
    else:
        print("Provide either --image or --data_dir")
