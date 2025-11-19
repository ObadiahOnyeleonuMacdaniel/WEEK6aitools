#!/usr/bin/env python3
"""
train_and_convert_recycle_model.py

Train a lightweight recyclable-items image classifier using MobileNetV2 (transfer learning),
convert to TensorFlow Lite (float32, float16, and optionally int8 quantization),
and evaluate the TFLite models on the test dataset.

Usage:
    python train_and_convert_recycle_model.py --dataset_dir ./dataset --epochs 10
"""

import argparse
import pathlib
import numpy as np
import tensorflow as tf
import os
from typing import Callable, Tuple

# -------------------------
# Configurable parameters
# -------------------------
AUTOTUNE = tf.data.AUTOTUNE
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 123

# -------------------------
# Utilities
# -------------------------
def get_datasets(data_dir: str, img_size=IMG_SIZE, batch_size=BATCH_SIZE, seed=SEED
                ) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, list]:
    """
    Load train/val/test datasets from directory with structure:
    data_dir/
      train/
        class_a/
        class_b/
      val/
      test/
    Returns: train_ds, val_ds, test_ds, class_names
    """
    data_dir = pathlib.Path(data_dir)
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"
    test_dir = data_dir / "test"

    if not (train_dir.exists() and val_dir.exists() and test_dir.exists()):
        raise FileNotFoundError("train/, val/, test/ directories must exist under dataset_dir")

    train_ds = tf.keras.preprocessing.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="int",
        batch_size=batch_size,
        image_size=img_size,
        seed=seed,
        shuffle=True
    )

    val_ds = tf.keras.preprocessing.image_dataset_from_directory(
        val_dir,
        labels="inferred",
        label_mode="int",
        batch_size=batch_size,
        image_size=img_size,
        seed=seed,
        shuffle=False
    )

    test_ds = tf.keras.preprocessing.image_dataset_from_directory(
        test_dir,
        labels="inferred",
        label_mode="int",
        batch_size=batch_size,
        image_size=img_size,
        seed=seed,
        shuffle=False
    )

    class_names = train_ds.class_names

    # Prefetch & cache for performance
    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
    test_ds = test_ds.cache().prefetch(buffer_size=AUTOTUNE)

    return train_ds, val_ds, test_ds, class_names


def data_augmentation():
    """Return a Sequential model for data augmentation."""
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.08),
        tf.keras.layers.RandomZoom(0.12),
        # You can add RandomContrast, RandomTranslation etc.
    ], name="data_augmentation")


# -------------------------
# Model construction
# -------------------------
def build_model(num_classes: int, img_size=IMG_SIZE) -> tf.keras.Model:
    """
    Build a lightweight MobileNetV2 based classifier.
    Freezes base model initially for transfer learning.
    """
    inputs = tf.keras.Input(shape=(*img_size, 3))
    x = data_augmentation()(inputs)
    # Preprocessing to match the backbone
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(*img_size, 3),
        include_top=False,
        weights='imagenet'  # transfer learning
    )
    base_model.trainable = False  # freeze

    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation='softmax')(x)

    model = tf.keras.Model(inputs, outputs, name="mobilenetv2_recycle")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=['accuracy']
    )
    return model


# -------------------------
# Training helper
# -------------------------
def fine_tune(model: tf.keras.Model, base_model, train_ds, val_ds, initial_epochs=5, fine_tune_epochs=5):
    """
    Train initial epochs with base frozen, then unfreeze last layers and fine-tune.
    """
    history = model.fit(train_ds, validation_data=val_ds, epochs=initial_epochs)
    # Unfreeze a small portion of the base model for fine-tuning
    base_model.trainable = True

    # Freeze all layers except the top few
    fine_tune_at = int(len(base_model.layers) * 0.8)
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=['accuracy']
    )
    history_fine = model.fit(train_ds, validation_data=val_ds, epochs=fine_tune_epochs)
    return history, history_fine


# -------------------------
# TFLite conversion
# -------------------------
def convert_to_tflite(keras_model: tf.keras.Model, out_path: str,
                      quantize: str = None, representative_ds: tf.data.Dataset = None) -> str:
    """
    Convert a Keras model to TFLite.
    quantize: None | "float16" | "int8"
    representative_ds: required for int8
    Returns path to the tflite file.
    """
    converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)

    if quantize is None:
        tflite_file = out_path
    elif quantize == "float16":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
        tflite_file = out_path.replace(".tflite", "_float16.tflite")
    elif quantize == "int8":
        if representative_ds is None:
            raise ValueError("Representative dataset is required for int8 quantization.")
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = representative_gen(representative_ds)
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.uint8
        converter.inference_output_type = tf.uint8
        tflite_file = out_path.replace(".tflite", "_int8.tflite")
    else:
        raise ValueError("Unsupported quantize option")

    tflite_model = converter.convert()
    with open(tflite_file, "wb") as f:
        f.write(tflite_model)
    print(f"Saved TFLite model to: {tflite_file}")
    return tflite_file


def representative_gen(dataset: tf.data.Dataset, num_samples=100):
    """
    Generator for representative dataset for post-training quantization.
    dataset: a batched dataset yielding (images, labels)
    yields: input arrays (float32) as needed for converter
    """
    # Flatten dataset to images only, stop after num_samples
    count = 0
    for batch in dataset:
        images = batch[0].numpy()
        for i in range(images.shape[0]):
            if count >= num_samples:
                return
            # Ensure image shape matches model input and dtype float32
            img = images[i:i+1].astype(np.float32)
            yield [img]
            count += 1


# -------------------------
# TFLite evaluation
# -------------------------
def evaluate_tflite_model(tflite_path: str, test_dataset: tf.data.Dataset, class_names: list):
    """
    Evaluate a TFLite model on a test dataset and print accuracy.
    """
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    # Determine if interpreter expects uint8 inputs (quantized) or float32
    input_dtype = input_details[0]['dtype']
    input_shape = input_details[0]['shape']

    total = 0
    correct = 0

    for images, labels in test_dataset:
        imgs = images.numpy()
        # Preprocess just like during training backbone preprocessing:
        imgs_pp = tf.keras.applications.mobilenet_v2.preprocess_input(imgs).numpy()

        # Resize or pad if necessary (should match training size)
        # For quantized models, we may need to scale inputs:
        if input_dtype == np.uint8:
            # Convert to uint8 using input_details scale & zero_point
            scale, zero_point = input_details[0].get('quantization', (1.0, 0))
            if scale == 0:
                scale = 1.0
            imgs_to_set = (imgs_pp / scale + zero_point).astype(np.uint8)
        else:
            imgs_to_set = imgs_pp.astype(np.float32)

        for i in range(imgs_to_set.shape[0]):
            input_data = np.expand_dims(imgs_to_set[i], axis=0)
            interpreter.set_tensor(input_details[0]['index'], input_data)
            interpreter.invoke()
            out = interpreter.get_tensor(output_details[0]['index'])
            pred = np.argmax(out, axis=1)[0]
            if pred == int(labels.numpy()[i]):
                correct += 1
            total += 1

    acc = correct / total if total else 0.0
    print(f"TFLite model ({os.path.basename(tflite_path)}) accuracy on test set: {acc:.4f}")
    return acc


# -------------------------
# Main orchestration
# -------------------------
def main(args):
    train_ds, val_ds, test_ds, class_names = get_datasets(args.dataset_dir, img_size=IMG_SIZE, batch_size=BATCH_SIZE)
    num_classes = len(class_names)
    print("Classes:", class_names)

    model = build_model(num_classes)
    model.summary()

    # Train: initial and fine-tune
    initial_epochs = max(1, args.epochs // 3)
    fine_tune_epochs = max(1, args.epochs - initial_epochs)
    history1 = model.fit(train_ds, validation_data=val_ds, epochs=initial_epochs)

    # Fine tune: unfreeze last part of the base model
    base_model = model.get_layer(index=3)  # data_aug (0), preprocess (1), base_model (2)? safer to find by name
    # Safer resolution: find mobilenetv2 layer by name
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) and 'mobilenetv2' in layer.name.lower():
            base_model = layer
            break

    # Unfreeze & fine-tune
    base_model.trainable = True
    fine_tune_at = int(len(base_model.layers) * 0.8)
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    history2 = model.fit(train_ds, validation_data=val_ds, epochs=fine_tune_epochs)

    # Evaluate Keras model
    loss, acc = model.evaluate(test_ds)
    print(f"Keras model test accuracy: {acc:.4f}")

    # Save Keras model
    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    keras_path = out_dir / "recycle_model.keras"
    model.save(keras_path)
    print(f"Saved Keras model to: {keras_path}")

    # Convert to TFLite (default float32)
    tflite_path = str(out_dir / "recycle_model.tflite")
    convert_to_tflite(model, tflite_path, quantize=None)

    # float16 quantization
    convert_to_tflite(model, tflite_path, quantize="float16")

    # int8 quantization - requires representative dataset (use train or val)
    if args.do_int8:
        rep_ds = train_ds.unbatch().batch(1).map(lambda x, y: (tf.image.resize(x, IMG_SIZE), y)).take(200)
        # Important: the representative generator expects raw images as float32 preprocessed as in conversion time,
        # but converter.representative_dataset will call the generator and use the yielded arrays to calibrate.
        convert_to_tflite(model, tflite_path, quantize="int8", representative_ds=rep_ds)

    # Evaluate all produced tflite files
    for file in out_dir.glob("*.tflite"):
        evaluate_tflite_model(str(file), test_ds, class_names)

    print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and convert an image classifier to TFLite.")
    parser.add_argument("--dataset_dir", type=str, required=True, help="Path to dataset directory (with train/val/test subfolders).")
    parser.add_argument("--output_dir", type=str, default="./output", help="Where to save models.")
    parser.add_argument("--epochs", type=int, default=8, help="Total epochs (initial + fine-tune).")
    parser.add_argument("--do_int8", action="store_true", help="Produce int8 quantized TFLite using representative dataset.")
    args = parser.parse_args()
    main(args)
