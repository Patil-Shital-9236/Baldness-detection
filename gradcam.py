# gradcam.py
import tensorflow as tf
import numpy as np
import cv2

def find_last_conv_layer(model):
    """
    Recursively find the last Conv2D layer in a model (handles nested models).
    """
    last_conv = None
    def recurse(layer):
        nonlocal last_conv
        if isinstance(layer, tf.keras.layers.Conv2D):
            last_conv = layer
        elif isinstance(layer, tf.keras.Model):
            for l in layer.layers:
                recurse(l)
    for l in model.layers:
        recurse(l)
    if last_conv is None:
        raise ValueError(f"No Conv2D layer found in the model.")
    return last_conv

def build_gradcam_model(model):
    """
    Build a model that outputs conv layer activations + predictions
    """
    conv_layer = find_last_conv_layer(model)
    return tf.keras.Model(inputs=model.inputs,
                          outputs=[conv_layer.output, model.output])

def make_gradcam_heatmap(img_array, grad_model):
    """
    img_array: preprocessed image batch, shape=(1,H,W,3)
    grad_model: model outputting conv activations + predictions
    """
    img_tensor = tf.convert_to_tensor(img_array, dtype=tf.float32)
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_tensor)
        if predictions.shape[-1] == 1:
            class_channel = predictions[:, 0]
        else:
            class_idx = tf.argmax(predictions[0])
            class_channel = predictions[:, class_idx]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    heatmap /= tf.reduce_max(heatmap) + 1e-12
    return heatmap.numpy()

def overlay_gradcam_on_image(image_bgr, heatmap, alpha=0.4):
    """
    Overlay Grad-CAM heatmap on BGR image
    """
    heatmap = cv2.resize(heatmap, (image_bgr.shape[1], image_bgr.shape[0]))
    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(heatmap_color, alpha, image_bgr, 1 - alpha, 0)
    return overlay
