import cv2
import numpy as np
import glob

def find_crop_box(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
    
    h_img, w_img = img.shape[:2]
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
    # ONLY look at the region of the duct!
    duct_region = thresh[duct_top:duct_bottom+1, :]
    col_sums = np.sum(duct_region, axis=0) // 255
    
    dense_cols = np.where(col_sums > 10)[0] # at least 10 pixels in the column
    if len(dense_cols) == 0:
        return None
    
    duct_left = dense_cols[0]
    duct_right = dense_cols[-1]
    
    # 3. Include ticks/labels below the duct
    # Look down from duct_bottom for any non-empty rows within 40 pixels
    bottom = duct_bottom
    for y in range(duct_bottom + 1, min(duct_bottom + 40, h_img)):
        if np.sum(thresh[y, duct_left:duct_right+1] // 255) > 5:
            bottom = y
            
    pad = 5
    top = max(0, duct_top - pad)
    bottom = min(h_img, bottom + pad)
    left = max(0, duct_left - pad)
    right = min(w_img, duct_right + pad)
    
    return left, top, right, bottom

images = glob.glob('data/images/*.png')[:5]
for img_path in images:
    img = cv2.imread(img_path)
    box = find_crop_box(img)
    l, t, r, b = box
    print(f"{img_path}: l={l}, t={t}, r={r}, b={b}, width={r-l}, height={b-t}")
