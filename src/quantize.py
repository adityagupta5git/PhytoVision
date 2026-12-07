import os
import pathlib
import tensorflow as tf
import numpy as np
from PIL import Image

def main():
    ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
    DATA_DIR = ROOT_DIR / 'data'
    MODELS_DIR = ROOT_DIR / 'models'
    
    BASELINE_MODEL_PATH = MODELS_DIR / 'baseline_mobilenetv2.keras'
    QUANT_MODEL_PATH = MODELS_DIR / 'phytovision_int8.tflite'

    print(f'[*] Root Directory: {ROOT_DIR}')
    print(f'[*] Baseline Model Path: {BASELINE_MODEL_PATH}')
    print(f'[*] Target Quantized Path: {QUANT_MODEL_PATH}')

    if not BASELINE_MODEL_PATH.exists():
        raise FileNotFoundError(
            f'Baseline model not found at {BASELINE_MODEL_PATH}. '
            f'Please run  python src/train.py first!'
        )

    image_paths = list(DATA_DIR.rglob('*.jpg')) + list(DATA_DIR.rglob('*.png')) + list(DATA_DIR.rglob('*.jpeg'))
    print(f'[*] Found {len(image_paths)} total images for representative calibration dataset.')
    
    if len(image_paths) == 0:
        raise ValueError(f'No images found in {DATA_DIR}! Run data generator or populate data/.')

    calibration_paths = image_paths[:150]
    print(f'[*] Using {len(calibration_paths)} images for dynamic range calibration.')

    def representative_dataset_gen():
        for img_path in calibration_paths:
            img = Image.open(img_path).convert('RGB').resize((224, 224))
            img_array = np.array(img, dtype=np.float32)
            img_array = np.expand_dims(img_array, axis=0)
            yield [img_array]

    print('[*] Loading Keras model into TFLiteConverter...')
    model = tf.keras.models.load_model(BASELINE_MODEL_PATH)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset_gen

    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.float32
    converter.inference_output_type = tf.float32

    print('[*] Performing Post-Training INT8 Quantization (PTQ)...')
    tflite_quant_model = converter.convert()

    with open(QUANT_MODEL_PATH, 'wb') as f:
        f.write(tflite_quant_model)

    print(f'[+] Successfully exported INT8 model to: {QUANT_MODEL_PATH}')

    baseline_size_bytes = os.path.getsize(BASELINE_MODEL_PATH)
    quantized_size_bytes = len(tflite_quant_model)

    baseline_size_mb = baseline_size_bytes / (1024 * 1024)
    quantized_size_mb = quantized_size_bytes / (1024 * 1024)
    reduction_pct = ((baseline_size_mb - quantized_size_mb) / baseline_size_mb) * 100

    print('\n' + '='*60)
    print('       PHYTOVISION POST-TRAINING QUANTIZATION BENCHMARK      ')
    print('='*60)
    print(f'  Baseline Model (FP32 Keras) : {baseline_size_mb:.2f} MB')
    print(f'  Quantized Model (INT8 TFLite): {quantized_size_mb:.2f} MB')
    print(f'  Footprint Reduction         : {reduction_pct:.2f}% Compression')
    print(f'  Target Hardware Deployment  : Edge / Embedded / Mobile')
    print('='*60 + '\n')

if __name__ == '__main__':
    main()
