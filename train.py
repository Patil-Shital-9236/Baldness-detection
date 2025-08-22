import os
import argparse
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import VGG16
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve
import matplotlib.pyplot as plt
import csv

def build_datasets(data_dir, img_size, batch_size, val_split=0.2, seed=1337):
    train_ds = tf.keras.preprocessing.image_dataset_from_directory(
        data_dir,
        validation_split=val_split,
        subset="training",
        seed=seed,
        image_size=img_size,
        batch_size=batch_size,
    )
    val_ds = tf.keras.preprocessing.image_dataset_from_directory(
        data_dir,
        validation_split=val_split,
        subset="validation",
        seed=seed,
        image_size=img_size,
        batch_size=batch_size,
    )
    class_names = train_ds.class_names
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.shuffle(1000).prefetch(AUTOTUNE)
    val_ds = val_ds.prefetch(AUTOTUNE)
    return train_ds, val_ds, class_names

def compute_class_weights(train_ds, class_names):
    counts = {name: 0 for name in class_names}
    for _, labels in train_ds.unbatch():
        label = int(labels.numpy())
        counts[class_names[label]] += 1
    total = sum(counts.values())
    class_weights = {i: total / (len(class_names) * counts[name] + 1e-6)
                     for i, name in enumerate(class_names)}
    return class_weights, counts

def make_model(img_size=(224, 224), l2_reg=1e-4, dropout=0.3):
    data_augmentation = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.1),
        layers.RandomContrast(0.1),
    ], name="augmentation")

    base = VGG16(weights="imagenet", include_top=False, input_shape=img_size + (3,))
    base.trainable = False

    inputs = keras.Input(shape=img_size + (3,))
    x = data_augmentation(inputs)
    x = layers.Rescaling(1./255)(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu", kernel_regularizer=keras.regularizers.l2(l2_reg))(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(inputs, outputs, name="vgg16_baldness"), base

def plot_confusion_matrix(cm, class_names, out_path):
    fig = plt.figure(figsize=(4,4))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45)
    plt.yticks(tick_marks, class_names)

    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                     ha="center",
                     color="white" if cm[i, j] > thresh else "black")

    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

def save_history_csv(history, out_path):
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(history.history.keys())
        for i in range(len(history.history["loss"])):
            writer.writerow([history.history[k][i] for k in history.history.keys()])

def best_threshold(y_true, y_prob):
    """Finds threshold with best F1 score."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    f1_scores = 2 * precisions * recalls / (precisions + recalls + 1e-6)
    best_idx = np.argmax(f1_scores)
    return thresholds[best_idx], f1_scores[best_idx]

def train(args):
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    img_size = tuple(args.img_size)
    train_ds, val_ds, class_names = build_datasets(args.data_dir, img_size, args.batch_size, args.val_split)
    print("Classes:", class_names)

    class_weights, counts = compute_class_weights(train_ds, class_names)
    print("Class counts:", counts)
    print("Class weights:", class_weights)

    model, base = make_model(img_size=img_size, l2_reg=args.l2, dropout=args.dropout)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=args.lr),
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.Precision(), keras.metrics.Recall(), keras.metrics.AUC()],
    )

    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
        keras.callbacks.ModelCheckpoint(args.model_out, monitor="val_auc", mode="max", save_best_only=True,
                                        verbose=1, save_weights_only=False),
    ]

    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs,
                        class_weight=class_weights, callbacks=callbacks, verbose=1)

    save_history_csv(history, "reports/history.csv")

    # Evaluate with best threshold
    y_true, y_prob = [], []
    for x_batch, y_batch in val_ds:
        y_prob.extend(model.predict(x_batch, verbose=0).ravel())
        y_true.extend(y_batch.numpy().astype(int).tolist())

    y_true, y_prob = np.array(y_true), np.array(y_prob)
    th, best_f1 = best_threshold(y_true, y_prob)
    print(f"Optimal threshold = {th:.3f}, Best F1 = {best_f1:.3f}")
    # after: print(f"Optimal threshold = {th:.3f}, Best F1 = {best_f1:.3f}")
    with open("reports/best_threshold.txt", "w") as f:
        f.write(str(float(th)))

    y_pred = (y_prob >= th).astype(int)

    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    with open("reports/classification_report.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class","precision","recall","f1-score","support"])
        for cls in class_names + ["accuracy","macro avg","weighted avg"]:
            row = [cls]
            if cls == "accuracy":
                row += ["", "", report["accuracy"], len(y_true)]
            else:
                row += [report[cls]["precision"], report[cls]["recall"],
                        report[cls]["f1-score"], report[cls]["support"]]
            writer.writerow(row)

    cm = confusion_matrix(y_true, y_pred)
    plot_confusion_matrix(cm, class_names, "reports/confusion_matrix.png")
    print("Training complete. Best model saved to:", args.model_out)

    return model, train_ds, val_ds, class_names

def unfreeze_last_n(base_model, n):
    """Unfreeze last N layers of a base model."""
    trainable_layers = [l for l in base_model.layers if isinstance(l, layers.Conv2D) or isinstance(l, layers.Dense)]
    for l in trainable_layers[-n:]:
        l.trainable = True

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True, help="Path to dataset root with subfolders per class")
    parser.add_argument("--val_split", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--img_size", type=int, nargs=2, default=[224,224])
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--l2", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--model_out", type=str, default="models/vgg16_baldness.h5")
    parser.add_argument("--fine_tune", type=int, default=0, help="Unfreeze last N layers of base model for fine-tuning")
    args = parser.parse_args()

    model, train_ds, val_ds, class_names = train(args)

    if args.fine_tune > 0:
        print(f"Fine-tuning last {args.fine_tune} layers...")
        model = tf.keras.models.load_model(args.model_out)

        # locate VGG16 base
        base = None
        for layer in model.layers:
            if isinstance(layer, keras.Model) and "vgg16" in layer.name.lower():
                base = layer
        if base is None:
            print("⚠️ Could not find VGG16 base inside model. Skipping fine-tuning.")
        else:
            unfreeze_last_n(base, args.fine_tune)
            model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=args.lr/10),
                loss="binary_crossentropy",
                metrics=["accuracy", keras.metrics.Precision(), keras.metrics.Recall(), keras.metrics.AUC()],
            )
            callbacks = [
                keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
                keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
                keras.callbacks.ModelCheckpoint(args.model_out, monitor="val_auc", mode="max", save_best_only=True,
                                                verbose=1, save_weights_only=False),
            ]
            model.fit(train_ds, validation_data=val_ds, epochs=max(5, args.epochs//2), callbacks=callbacks)
            model.save(args.model_out)
            print("✅ Fine-tuning complete. Best model saved.")
