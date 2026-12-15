import cv2
import numpy as np

def preprocess_image(image_bytes):
    """Convert an uploaded image into an 8x8 feature image for the classifier."""
    data = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("The uploaded file is not a valid image.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Otsu thresholding separates the digit from its background.
    _, binary = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Remove tiny isolated noise and find the main digit area.
    kernel = np.ones((2, 2), np.uint8)
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    points = cv2.findNonZero(cleaned)

    if points is None:
        raise ValueError("No clear digit was found. Try a darker, clearer digit.")

    x, y, w, h = cv2.boundingRect(points)
    digit = cleaned[y:y+h, x:x+w]

    # Put the digit in the centre of a square canvas while preserving proportions.
    side = max(w, h) + 12
    canvas = np.zeros((side, side), dtype=np.uint8)
    x_offset = (side - w) // 2
    y_offset = (side - h) // 2
    canvas[y_offset:y_offset+h, x_offset:x_offset+w] = digit

    # The built-in scikit-learn digits dataset uses 8x8 images with values 0–16.
    small = cv2.resize(canvas, (8, 8), interpolation=cv2.INTER_AREA)
    features = (small.astype("float32") / 255.0) * 16.0
    return image, gray, cleaned, small, features.reshape(1, -1)
