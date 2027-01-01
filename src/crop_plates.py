import cv2
import numpy as np
import glob
import os
from ultralytics import YOLO

# 1. Load YOUR trained weights (update 'train-3' to whichever run folder has your best.pt)
model = YOLO("/Users/praveen/PycharmProjects/gramPositive/src/runs/segment/train-4/weights/best.pt")

# 2. Use absolute path and match both .jpg and .jpeg across all class subfolders

# paste the path to folder which has enterococcus and staphylococcus images
raw_dir = "/Users/praveen/PycharmProjects/gramPositive/data/raw_images"

# This is the path where cropped images will be stored by our model
out_base = "/Users/praveen/PycharmProjects/gramPositive/data/cropped_plates"

img_paths = glob.glob(f"{raw_dir}/*/*.jpg") + glob.glob(f"{raw_dir}/*/*.jpeg")
print(f"Found {len(img_paths)} images")
i = 0

for img_path in img_paths:
    img = cv2.imread(img_path)
    if img is None:
        print(f"Could not read: {img_path}")
        continue

    h, w = img.shape[:2]
    results = model.predict(img, conf=0.5, verbose=False)[0]
    if i==0:
        print("results",results)
        i += 1
    if results.masks is None:
        print(f"No plate detected: {img_path}")
        continue

    # Get the detected mask and resize to original image dimensions
    mask = results.masks.data[0].cpu().numpy()
    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    binary_mask = (mask > 0.5).astype(np.uint8) * 255

    # Erode inward to remove the plastic rim and edge reflections
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    eroded_mask = cv2.erode(binary_mask, kernel, iterations=1)

    # Apply mask and crop to the tight bounding box
    masked_img = cv2.bitwise_and(img, img, mask=eroded_mask)
    x, y, bw, bh = cv2.boundingRect(eroded_mask)
    cropped_plate = masked_img[y:y+bh, x:x+bw]

    # 3. Preserve class subfolder (enterococcus / staphylococcus)
    class_name = os.path.basename(os.path.dirname(img_path))
    out_dir = os.path.join(out_base, class_name)
    os.makedirs(out_dir, exist_ok=True)

    filename = os.path.basename(img_path)
    cv2.imwrite(os.path.join(out_dir, filename), cropped_plate)