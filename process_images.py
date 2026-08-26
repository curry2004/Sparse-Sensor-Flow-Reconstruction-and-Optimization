import cv2
import numpy as np
import os
import glob
import sys
import argparse

parser = argparse.ArgumentParser(description="Process images by cropping white space and keeping the duct + axis.")
parser.add_argument("--input_dir", default="data/images", help="Input directory containing images")
parser.add_argument("--output_dir", default="data/processed_images", help="Output directory for processed images")
args = parser.parse_args()

input_dir = args.input_dir
output_dir = args.output_dir

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

def find_crop_box(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
    
    h_img, w_img = img.shape[:2]
    # zero out the outer 5 pixels to ignore the matplotlib border
    thresh[:5, :] = 0
    thresh[-5:, :] = 0
    thresh[:, :5] = 0
    thresh[:, -5:] = 0
    
    row_sums = np.sum(thresh, axis=1) // 255
    
    # 1. Find the top and bottom of the duct
    dense_rows = np.where(row_sums > 100)[0]
    if len(dense_rows) == 0:
        return None
    
    duct_top = dense_rows[0]
    duct_bottom = dense_rows[-1]
    
    # 2. Find the left and right of the duct
    duct_region = thresh[duct_top:duct_bottom+1, :]
    col_sums = np.sum(duct_region, axis=0) // 255
    
    dense_cols = np.where(col_sums > 10)[0] 
    if len(dense_cols) == 0:
        return None
    
    duct_left = dense_cols[0]
    duct_right = dense_cols[-1]
    
    # 3. Include ticks/labels below the duct
    bottom = duct_bottom
    for y in range(duct_bottom + 1, min(duct_bottom + 65, h_img)):
        if np.sum(thresh[y, duct_left:duct_right+1] // 255) > 5:
            bottom = y
            
    pad = 5
    top = max(0, duct_top - pad)
    bottom = min(h_img, bottom + pad)
    left = max(0, duct_left - pad)
    right = min(w_img, duct_right + pad)
    
    return left, top, right, bottom

processed_count = 0
for img_path in glob.glob(os.path.join(input_dir, "*.png")):
    img_name = os.path.basename(img_path)
    img = cv2.imread(img_path)
    if img is None:
        continue
    
    box = find_crop_box(img)
    if box is not None:
        l, t, r, b = box
        final_img = img[t:b, l:r]
    else:
        final_img = img
        
    cv2.imwrite(os.path.join(output_dir, img_name), final_img)
    processed_count += 1
    if processed_count % 50 == 0:
        print(f"Processed {processed_count} images...")

print(f"Done processing {processed_count} images.")
