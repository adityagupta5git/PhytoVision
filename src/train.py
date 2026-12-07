import os
import json
import pathlib
import tensorflow as tf
from tensorflow.keras import layers, models

def main():
    ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
    DATA_DIR = ROOT_DIR / 'data'
    MODELS_DIR = ROOT_DIR / 'models'
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    
    BASELINE_MODEL_PATH = MODELS_DIR / 'baseline_mobilenetv2.keras'
    CLASS_NAMES_PATH = MODELS_DIR / 'class_names.json'

    print(f'[*] Root Directory: {ROOT_DIR}')
    print(f'[*] Data Directory: {DATA_DIR}')

    IMAGE_SIZE = (224, 224)
    BATCH_SIZE = 16
    EPOCHS = 5

    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset='training',
        seed=123,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode='int'
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset='validation',
        seed=123,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode='int'
    )

    class_names = train_ds.class_names
    print(f'[*] Detected Classes ({len(class_names)}): {class_names}')

    with open(CLASS_NAMES_PATH, 'w', encoding='utf-8') as f:
        json.dump(class_names, f, indent=2)
    print(f'[+] Saved class names map to {CLASS_NAMES_PATH}')

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(100).prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip('horizontal_and_vertical'),
        layers.RandomRotation(0.2),
        layers.RandomZoom(0.2),
        layers.RandomContrast(0.2),
    ], name='data_augmentation')

    preprocess_input = tf.keras.applications.mobilenet_v2.preprocess_input

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights='imagenet'
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(224, 224, 3), name='input_layer')
    x = data_augmentation(inputs)
    x = preprocess_input(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(len(class_names), activation='softmax', name='classification_head')(x)

    model = tf.keras.Model(inputs, outputs, name='PhytoVision_Baseline_MobileNetV2')

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=['accuracy']
    )

    model.summary()

    print('\n[*] Starting Baseline MobileNetV2 Training...')
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS
    )

    model.save(BASELINE_MODEL_PATH)
    print(f'\n[+] Baseline model successfully saved to: {BASELINE_MODEL_PATH}')

if __name__ == '__main__':
    main()
