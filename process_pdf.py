import fitz
import os

pdf_path = "s42774-022-00121-1.pdf"
output_dir = "extracted_images"

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

doc = fitz.open(pdf_path)

img_count = 0
for i in range(len(doc)):
    page = doc[i]
    images = page.get_images()
    for img_index, img in enumerate(images):
        xref = img[0]
        base_image = doc.extract_image(xref)
        image_bytes = base_image["image"]
        image_ext = base_image["ext"]
        image_name = f"image_{img_count}.{image_ext}"
        image_path = os.path.join(output_dir, image_name)
        with open(image_path, "wb") as f:
            f.write(image_bytes)
        print(f"Extracted {image_name}")
        img_count += 1
print(f"Total extracted: {img_count}")
