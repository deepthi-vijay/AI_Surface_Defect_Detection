# AI-Based Intelligent Image Processing and Analysis System
**Course:** DSC4019 – Digital Image Processing

## Dataset selected
Use **NEU Surface Defect Database (NEU-DET)** from Kaggle:
https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database

This is specifically a hot-rolled steel surface dataset: 1,800 grayscale images, 200×200 pixels, six defect classes (300 images per class):
- `crazing` – fine network-like cracks
- `inclusion` – foreign particles/inclusions
- `patches` – irregular surface patches
- `pitted_surface` – small pits/cavities
- `rolled-in_scale` – oxide scale pressed into steel
- `scratches` – linear scratches

It is NOT a dataset of all possible materials or all bridge/road/concrete defects. The website accepts different surface images for image-processing demonstrations, but its trained AI classifier predicts only these six steel classes.

## 1. Folder layout
Extract the Kaggle ZIP under:
`AI_Surface_Defect_Detection/data/raw/NEU-DET/`

The downloaded dataset commonly has class folders under `train/images/` and `validation/images/`. Keep the folder names intact. The training script searches recursively for the six class folder names, so this layout is supported:
```
data/raw/NEU-DET/
  train/images/
    crazing/
    inclusion/
    patches/
    pitted_surface/
    rolled-in_scale/
    scratches/
  validation/images/
    crazing/
    inclusion/
    patches/
    pitted_surface/
    rolled-in_scale/
    scratches/
```
If your download has `NEU-DET/images` and XML annotations instead, use the classification version or reorganize the images into six class folders first. Do not place all images together without class folders.

## 2. Install and train in VS Code (Windows PowerShell)
Open this folder in VS Code. Open Terminal → New Terminal. Run:
```
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python train_model.py
```
If PowerShell blocks activation, run this once in that terminal:
```
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```
Training creates:
- `models/defect_classifier.joblib`
- `results/classification_report.csv`
- `results/confusion_matrix.png`

Record the test accuracy printed by the script. Do not invent or manually type an accuracy value.

## 3. Test the website locally
```
streamlit run app.py
```
Open the local address Streamlit prints. Upload one NEU-DET image and check every tab.

## 4. Deploy a public website link
1. Create/sign in to GitHub: https://github.com/
2. Create a **Public** repository named `AI-Surface-Defect-Detection`.
3. In VS Code, open Source Control (left sidebar), initialize repository if asked.
4. Stage the project files. Make sure `models/defect_classifier.joblib` is included.
5. Do NOT upload the full raw dataset ZIP or `data/raw/NEU-DET/`; `.gitignore` excludes it.
6. Commit with message `Initial surface defect analysis application`.
7. Publish/Push the repository to GitHub.
8. Open https://share.streamlit.io/ and sign in with GitHub.
9. Click **Create app** → select your repository → branch `main` → main file `app.py`.
10. In advanced settings choose Python 3.11 if available, then click **Deploy**.
11. Wait for the app to finish building. Copy the generated `https://....streamlit.app` URL and open it in an Incognito window to verify public access.

Streamlit Community Cloud deploys from a GitHub repository. The model file must be in the repository for predictions to work. Raw training images are not required on the deployed website.

## 5. What to demonstrate
1. Upload an original surface image and show validation.
2. Apply CLAHE / histogram equalization / denoising / sharpening.
3. Show histogram and Fourier spectrum / low-pass result.
4. Show thresholding, Canny, Sobel and morphology.
5. Show GLCM texture descriptors, contour count and Hu moments.
6. Show the six-class prediction and confidence scores.
7. Show test-set accuracy, classification report and confusion matrix from the training terminal/files.
8. Explain limitations: model trained on NEU steel images only; performance on other materials requires a representative labelled dataset and retraining.

## Troubleshooting
- `No labelled class folders found`: check that the six class folder names are preserved and that images are inside them.
- `ModuleNotFoundError`: activate `.venv` and run `pip install -r requirements.txt`.
- Streamlit prediction tab says model missing: run `python train_model.py`, then include `models/defect_classifier.joblib` in GitHub and push again.
- GitHub rejects a large file: do not upload the raw dataset. The trained SVM model is the required deployment artifact.
