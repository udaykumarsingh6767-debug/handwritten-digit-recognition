# Handwritten Digit Recognition System

A beginner-friendly Image Processing project that recognises a single handwritten digit (0–9) from an uploaded image.

## 1. Project overview

The application accepts an image, prepares it using image-processing techniques, and predicts the digit with a Support Vector Machine (SVM) classifier.

### Main features
- Upload a digit image (PNG, JPG, JPEG).
- Convert the image to grayscale.
- Reduce small noise using Gaussian blur and morphological opening.
- Separate the digit from the background using Otsu thresholding.
- Crop and centre the digit, then resize it to 8 × 8 pixels.
- Predict the digit from 0 to 9.
- Display the main processing stages.

## 2. Technology used

- Python
- OpenCV – image processing
- NumPy – numerical operations
- scikit-learn – SVM machine-learning model and built-in digits dataset
- Streamlit – simple web interface
- Joblib – save and load the trained model

## 3. Dataset

This beginner version uses `sklearn.datasets.load_digits()`. It is included with scikit-learn, so you do not need to download a separate dataset. It contains 1,797 labelled 8 × 8 handwritten digit images (digits 0–9).

The model is trained and tested using an 80:20 train-test split. The measured accuracy is printed when you train the model. This accuracy is for the built-in test split; it does not guarantee the same accuracy on every photo uploaded by a user.

## 4. Project folder structure

```text
handwritten_digit_recognition/
├── app.py
├── image_processing.py
├── train_model.py
├── requirements.txt
├── README.md
├── PROJECT_REPORT.md
├── .gitignore
├── models/
│   └── digit_model.joblib   (created after training)
└── sample_images/
```

## 5. Setup in VS Code

1. Install Python 3.10 or newer.
2. Download or clone this repository.
3. Open the project folder in VS Code.
4. Open Terminal → New Terminal.
5. Create a virtual environment:

   **Windows**
   ```bash
   py -m venv venv
   venv\Scripts\activate
   ```

   **macOS / Linux**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

6. Install libraries:

   ```bash
   python -m pip install -r requirements.txt
   ```

7. Train the model:

   ```bash
   python train_model.py
   ```

8. Start the application:

   ```bash
   streamlit run app.py
   ```

9. Streamlit will show a local URL in the terminal. Open it in your browser and upload an image with one handwritten digit.

## 6. How to prepare a good test image

- Write one large digit using a dark pen or marker.
- Use plain white paper.
- Keep the digit near the centre.
- Take a clear, well-lit photo.
- Avoid shadows, multiple digits, and decorative marks.

## 7. Image-processing workflow

1. Read the uploaded image.
2. Convert BGR colour to grayscale.
3. Apply Gaussian blur to reduce noise.
4. Apply Otsu thresholding to separate foreground and background.
5. Apply morphological opening to remove tiny noise.
6. Find the digit boundary and crop it.
7. Place the digit in the centre of a square canvas.
8. Resize it to 8 × 8 pixels.
9. Convert pixel values to the 0–16 range used by the training dataset.
10. Send the features to the trained SVM model for prediction.

## 8. GitHub upload instructions

Create a new **public** repository on GitHub, for example:
`handwritten-digit-recognition`

In the VS Code terminal, run these commands from inside the project folder:

```bash
git init
git add .
git commit -m "Add handwritten digit recognition project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/handwritten-digit-recognition.git
git push -u origin main
```

Replace `YOUR-USERNAME` with your GitHub username. Create the repository on GitHub first, and do not add a README there if this local project already has one.

### If Git says identity is unknown

```bash
git config --global user.name "Your Name"
git config --global user.email "your-email@example.com"
```

Then repeat the commit and push commands. GitHub may ask you to sign in through your browser.

### Updating the project later

```bash
git add .
git commit -m "Update project"
git push
```

## 9. Limitations

- This version is designed for one digit per image, not full words or sentences.
- The model is trained on small 8 × 8 sample images. Real phone photos can look different.
- For best results, use a clear dark digit on a plain light background.
- This is an educational project, not a security or identity-verification system.

## 10. Future improvements

- Train with the larger MNIST dataset.
- Add recognition of letters and full handwritten text.
- Add a drawing pad to write digits directly in the browser.
- Improve prediction for rotated, faint, or complex images.
