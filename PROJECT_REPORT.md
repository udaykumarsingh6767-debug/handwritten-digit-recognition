# PROJECT REPORT
## Handwritten Digit Recognition System Using Image Processing

### 1. Introduction
Handwritten digit recognition is a system that identifies numbers written by hand. People write the same number in different styles, sizes, and shapes. A computer can use image processing and machine learning to study the image and predict the digit. This project recognises one handwritten digit from 0 to 9.

### 2. Problem Statement
Reading handwritten numbers manually can take time. The aim is to develop a simple computer program that accepts a digit image, improves the image, and predicts the number automatically.

### 3. Objectives
- To accept an image containing a handwritten digit.
- To convert the image into a form suitable for computer processing.
- To remove small noise and separate the digit from its background.
- To resize and prepare the digit for classification.
- To predict the digit from 0 to 9.
- To display the processed image and prediction.

### 4. Dataset
The project uses the built-in handwritten digits dataset available in scikit-learn. It contains 1,797 labelled images of digits from 0 to 9. Each image is represented as an 8 × 8 grid of pixel values. The dataset is divided into training and testing parts in an 80:20 ratio.

### 5. Tools and Technologies
- Python: main programming language.
- OpenCV: image reading, grayscale conversion, filtering, thresholding, cropping, and resizing.
- NumPy: image-array calculations.
- scikit-learn: dataset and Support Vector Machine classifier.
- Streamlit: user interface.
- Joblib: saving and loading the trained model.

### 6. Methodology
**Step 1 – Image input:** The user uploads a picture containing one handwritten digit.

**Step 2 – Grayscale conversion:** The colour image is converted into a grayscale image. This reduces unnecessary colour information.

**Step 3 – Noise reduction:** Gaussian blur reduces small unwanted variations. Morphological opening removes some tiny isolated marks.

**Step 4 – Thresholding:** Otsu thresholding separates the digit from the background.

**Step 5 – Cropping:** The program finds the boundary of the digit and crops the main digit area.

**Step 6 – Resizing:** The digit is placed in a square canvas and resized to 8 × 8 pixels.

**Step 7 – Classification:** The prepared pixel values are passed to an SVM model. The model predicts the most likely digit.

**Step 8 – Output:** The predicted digit and intermediate processed images are displayed.

### 7. System Requirements
**Hardware:** Computer or laptop, minimum 4 GB RAM, keyboard, and mouse.

**Software:** Windows/macOS/Linux, Python 3.10+, and Visual Studio Code or another Python editor.

### 8. Expected Output
When a user uploads a clear image of a single handwritten digit, the application displays the original image, grayscale image, thresholded image, resized image, and predicted digit.

### 9. Advantages
- Easy to use.
- Reduces manual reading work for simple digit images.
- Demonstrates important image-processing operations.
- Uses a dataset included with the scikit-learn package.
- Can be extended for more advanced handwriting recognition.

### 10. Limitations
- It recognises one digit at a time.
- Handwriting styles vary, so predictions may not always be correct.
- Poor lighting, shadows, and unclear images can affect results.
- The small training images differ from some real-world photographs.

### 11. Future Scope
The project can be improved by using the larger MNIST dataset, adding a drawing pad, recognising multiple digits, and extending the system to handwritten letters and words.

### 12. Conclusion
The Handwritten Digit Recognition System demonstrates how image processing and machine learning can work together. The image is cleaned, converted, cropped, and resized before an SVM classifier predicts the digit. This project provides a simple practical understanding of image processing and basic machine learning.

### 13. References
1. Scikit-learn documentation – https://scikit-learn.org/
2. OpenCV documentation – https://docs.opencv.org/
3. Streamlit documentation – https://docs.streamlit.io/
