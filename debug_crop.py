import cv2
import numpy as np

img = cv2.imread('data/images/untitled_000001.png')
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

margin = 5
gray = gray[margin:-margin, margin:-margin]

_, thresh = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)

row_sums = np.sum(thresh, axis=1) // 255

dense_rows = np.where(row_sums > 400)[0] # duct should span most of the width (which is 738)

if len(dense_rows) > 0:
    print(f"Dense rows (width > 400): {dense_rows[0]} to {dense_rows[-1]} (height: {dense_rows[-1]-dense_rows[0]})")
    # let's look at a smaller threshold to capture the duct boundaries
    duct_rows = np.where(row_sums > 50)[0]
    print(f"Moderate rows (width > 50): {duct_rows[0]} to {duct_rows[-1]} (height: {duct_rows[-1]-duct_rows[0]})")
else:
    print("No dense rows found! Max row sum:", np.max(row_sums))

# Find the widest contiguous block of rows with > 50 sum
