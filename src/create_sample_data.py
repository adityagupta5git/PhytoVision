import os
import pathlib
import random
import numpy as np
from PIL import Image, ImageDraw

def generate_dataset():
    ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
    data_dir = ROOT_DIR / 'data'
    classes = ['Tomato___Early_blight', 'Tomato___Late_blight', 'Tomato___healthy']

    for c in classes:
        (data_dir / c).mkdir(parents=True, exist_ok=True)

    def generate_leaf_image(class_name):
        img = Image.new('RGB', (224, 224), color=(34, 40, 49))
        draw = ImageDraw.Draw(img)
        
        leaf_color = (46, 139, 87) if class_name == 'Tomato___healthy' else (60, 120, 60)
        draw.ellipse([30, 20, 194, 204], fill=leaf_color)
        draw.line([112, 20, 112, 204], fill=(30, 90, 40), width=4)
        
        for y in range(40, 190, 25):
            draw.line([112, y, 60, y + 20], fill=(35, 100, 45), width=2)
            draw.line([112, y, 164, y + 20], fill=(35, 100, 45), width=2)
            
        if class_name == 'Tomato___Early_blight':
            for _ in range(random.randint(4, 7)):
                cx = random.randint(60, 160)
                cy = random.randint(50, 170)
                r = random.randint(12, 22)
                draw.ellipse([cx-r, cy-r, cx+r, cy+r], fill=(120, 66, 18), outline=(60, 30, 10))
                if r > 6:
                    draw.ellipse([cx-r+4, cy-r+4, cx+r-4, cy+r-4], fill=(80, 40, 10))
                    
        elif class_name == 'Tomato___Late_blight':
            for _ in range(random.randint(3, 6)):
                cx = random.randint(50, 170)
                cy = random.randint(40, 180)
                rx = random.randint(15, 30)
                ry = random.randint(15, 30)
                draw.ellipse([cx-rx-3, cy-ry-3, cx+rx+3, cy+ry+3], fill=(160, 160, 100))
                draw.ellipse([cx-rx, cy-ry, cx+rx, cy+ry], fill=(40, 30, 25))

        arr = np.array(img).astype(np.int16)
        noise = np.random.randint(-10, 10, arr.shape)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)

    total_created = 0
    for c in classes:
        target_folder = data_dir / c
        for i in range(50):
            leaf_img = generate_leaf_image(c)
            leaf_img.save(target_folder / f'{c}_{i:03d}.jpg', quality=95)
            total_created += 1

    print(f'Successfully generated {total_created} synthetic leaf samples across 3 classes in {data_dir}')

if __name__ == '__main__':
    generate_dataset()
