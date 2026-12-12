import io, os, joblib, cv2, numpy as np, pandas as pd, streamlit as st
import matplotlib.pyplot as plt
from PIL import Image
from skimage.feature import graycomatrix, graycoprops

st.set_page_config(page_title="AI Surface Defect Analysis", page_icon="🏭", layout="wide")
st.title("🏭 AI-Based Intelligent Image Processing and Analysis System")
st.caption("DSC4019 · Digital Image Processing Mini Project · Surface Defect Analysis")
st.markdown("Upload a surface image to explore enhancement, frequency analysis, segmentation, feature extraction and AI-based steel-defect classification.")

MODEL_PATH = "models/defect_classifier.joblib"

def read_image(upload):
    data = np.frombuffer(upload.getvalue(), np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("The uploaded file could not be decoded as an image.")
    return bgr

def fig_show(image, title, cmap=None):
    fig, ax = plt.subplots(figsize=(5, 4))
    if len(image.shape) == 2:
        ax.imshow(image, cmap=cmap or "gray")
    else:
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    ax.set_title(title); ax.axis("off"); st.pyplot(fig); plt.close(fig)

def glcm_features(gray):
    small = cv2.resize(gray, (128, 128))
    q = (small // 16).astype(np.uint8)
    g = graycomatrix(q, distances=[1], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
                     levels=16, symmetric=True, normed=True)
    vals = []
    for prop in ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]:
        vals.extend(graycoprops(g, prop).flatten().tolist())
    return vals

uploaded = st.file_uploader("Upload a surface image", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"])
if uploaded:
    try:
        bgr = read_image(uploaded)
        h, w = bgr.shape[:2]
        if h < 16 or w < 16:
            st.error("Image is too small. Upload an image at least 16 × 16 pixels.")
            st.stop()
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        c1, c2, c3 = st.columns(3)
        c1.metric("Width", f"{w} px"); c2.metric("Height", f"{h} px"); c3.metric("Channels", "3 (RGB/BGR)")
        st.subheader("1 · Image acquisition")
        a, b = st.columns(2)
        with a: st.image(rgb, caption="Original uploaded image", use_container_width=True)
        with b:
            st.write("**Image validation**")
            st.success("Valid image file")
            st.write(f"Dimensions: {w} × {h}")
            st.write(f"Colour channels: {bgr.shape[2]}")
            st.write(f"File size: {len(uploaded.getvalue())/1024:.1f} KB")

        tabs = st.tabs(["Enhancement", "Frequency analysis", "Segmentation & edges", "Feature extraction", "AI classification", "Evaluation"])
        with tabs[0]:
            st.subheader("2 · Preprocessing and enhancement")
            col1, col2 = st.columns(2)
            with col1:
                st.write("**Grayscale image**"); fig_show(gray, "Grayscale")
                st.write("**Histogram**")
                fig, ax = plt.subplots(); ax.hist(gray.ravel(), bins=256); ax.set_xlabel("Intensity"); ax.set_ylabel("Pixel count")
                st.pyplot(fig); plt.close(fig)
            with col2:
                method = st.selectbox("Enhancement method", ["CLAHE contrast enhancement", "Histogram equalization", "Gaussian smoothing", "Median denoising", "Bilateral denoising", "Sharpening"])
                if method == "CLAHE contrast enhancement":
                    result = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(gray)
                elif method == "Histogram equalization": result = cv2.equalizeHist(gray)
                elif method == "Gaussian smoothing": result = cv2.GaussianBlur(gray, (5,5), 0)
                elif method == "Median denoising": result = cv2.medianBlur(gray, 5)
                elif method == "Bilateral denoising": result = cv2.bilateralFilter(gray, 9, 75, 75)
                else:
                    blur = cv2.GaussianBlur(gray, (0,0), 3)
                    result = cv2.addWeighted(gray, 1.7, blur, -0.7, 0)
                fig_show(result, method)
                st.download_button("Download enhanced image", cv2.imencode(".png", result)[1].tobytes(), "enhanced_image.png", "image/png")
        with tabs[1]:
            st.subheader("3 · Frequency-domain analysis")
            f = np.fft.fft2(gray.astype(np.float32))
            shifted = np.fft.fftshift(f)
            magnitude = 20*np.log(np.abs(shifted)+1)
            fig, ax = plt.subplots(); ax.imshow(magnitude, cmap="magma"); ax.set_title("Fourier magnitude spectrum"); ax.axis("off")
            st.pyplot(fig); plt.close(fig)
            radius = st.slider("Low-pass filter radius", 5, max(10, min(h,w)//2), min(30, max(10,min(h,w)//2)))
            rows, cols = gray.shape
            crow, ccol = rows//2, cols//2
            mask = np.zeros((rows, cols), np.uint8)
            cv2.circle(mask, (ccol,crow), radius, 1, -1)
            filtered = np.fft.ifft2(np.fft.ifftshift(shifted*mask))
            filtered = np.uint8(np.clip(np.abs(filtered), 0, 255))
            fig_show(filtered, "Low-pass filtered reconstruction")
            st.caption("The low-pass filter preserves slowly varying image information and suppresses high-frequency detail/noise. This is a demonstration, not a defect detector.")
            st.download_button("Download frequency-filtered image", cv2.imencode(".png", filtered)[1].tobytes(), "frequency_filtered.png", "image/png")
        with tabs[2]:
            st.subheader("4 · Segmentation, edge detection and morphology")
            t = st.slider("Threshold value", 0, 255, 127)
            _, thresh = cv2.threshold(gray, t, 255, cv2.THRESH_BINARY)
            canny1 = st.slider("Canny lower threshold", 0, 255, 60)
            canny2 = st.slider("Canny upper threshold", canny1+1, 300, 150)
            edges = cv2.Canny(gray, canny1, canny2)
            sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            sobel = cv2.convertScaleAbs(cv2.magnitude(sobelx, sobely))
            kernel = np.ones((3,3), np.uint8)
            morph = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
            d1,d2 = st.columns(2)
            with d1: fig_show(thresh, "Binary threshold segmentation"); fig_show(edges, "Canny edges")
            with d2: fig_show(sobel, "Sobel gradient magnitude"); fig_show(morph, "Morphological opening")
            st.download_button("Download edge map", cv2.imencode(".png", edges)[1].tobytes(), "canny_edges.png", "image/png")
        with tabs[3]:
            st.subheader("5 · Shape, texture and colour features")
            hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0,1,2], None, [8,8,8], [0,180,0,256,0,256]).flatten()
            edges2 = cv2.Canny(gray, 80, 160)
            contours, _ = cv2.findContours(edges2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            areas = [cv2.contourArea(c) for c in contours]
            moments = cv2.HuMoments(cv2.moments(gray)).flatten()
            texture = glcm_features(gray)
            data = {"Feature group":["Colour histogram bins","Shape contours","Hu moments","GLCM texture values"],
                    "Number of values":[len(hist), len(areas), len(moments), len(texture)]}
            st.dataframe(pd.DataFrame(data), use_container_width=True)
            st.write("**Texture descriptors (GLCM)**")
            st.dataframe(pd.DataFrame({"Descriptor":[p for p in ["Contrast","Dissimilarity","Homogeneity","Energy","Correlation","ASM"] for _ in range(4)],
                                       "Direction":["0°","45°","90°","135°"]*6,
                                       "Value":texture}), use_container_width=True)
            st.write(f"Detected contour count: **{len(contours)}**")
            st.caption("These descriptors numerically summarize colour distribution, boundary geometry and local texture.")
        with tabs[4]:
            st.subheader("6 · Intelligent surface-defect classification")
            if os.path.exists(MODEL_PATH):
                model = joblib.load(MODEL_PATH)
                from skimage.feature import hog
                resized = cv2.resize(gray, (64,64))
                hog_vec = hog(resized, orientations=9, pixels_per_cell=(8,8), cells_per_block=(2,2), feature_vector=True)
                hsv_small = cv2.resize(hsv, (128,128))
                color_vec = []
                for ch, bins, rng in [(0,8,[0,180]),(1,8,[0,256]),(2,8,[0,256])]:
                    hist1 = cv2.calcHist([hsv_small],[ch],None,[bins],rng).flatten()
                    color_vec.extend((hist1/(hist1.sum()+1e-8)).tolist())
                feature = np.hstack([hog_vec, color_vec, glcm_features(gray)]).reshape(1,-1)
                pred = model.predict(feature)[0]
                st.success(f"Predicted steel surface defect: **{str(pred).replace('_',' ').title()}**")
                if hasattr(model, "predict_proba"):
                    probs = model.predict_proba(feature)[0]
                    st.dataframe(pd.DataFrame({"Defect class":model.classes_, "Confidence (%)":np.round(probs*100,2)}).sort_values("Confidence (%)",ascending=False), use_container_width=True)
                st.caption("Prediction is limited to the six steel-defect classes represented in the training dataset. Confidence is a model score, not a guarantee.")
            else:
                st.warning("The trained model file is not present yet. Follow the README: download NEU-DET, run train_model.py, then upload models/defect_classifier.joblib to GitHub.")
        with tabs[5]:
            st.subheader("7 · Image quality and computational evaluation")
            denoised = cv2.medianBlur(gray, 3)
            mse = float(np.mean((gray.astype(float)-denoised.astype(float))**2))
            psnr = float("inf") if mse == 0 else 20*np.log10(255/np.sqrt(mse))
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            metrics = pd.DataFrame({"Metric":["Mean intensity","Standard deviation","Sharpness (Laplacian variance)","MSE: original vs median filtered","PSNR: original vs median filtered (dB)"],
                                    "Value":[gray.mean(),gray.std(),sharpness,mse,psnr]})
            st.dataframe(metrics, use_container_width=True)
            st.caption("PSNR/MSE compare the uploaded image with a median-filtered version; sharpness uses Laplacian variance. These are image-quality indicators, not classification accuracy.")
            st.markdown("**Classifier test-set evaluation**")
            if os.path.exists("results/classification_report.csv"):
                st.dataframe(pd.read_csv("results/classification_report.csv", index_col=0), use_container_width=True)
            if os.path.exists("results/confusion_matrix.png"):
                st.image("results/confusion_matrix.png", caption="Confusion matrix from held-out test images", use_container_width=True)
            if not os.path.exists("results/classification_report.csv"):
                st.info("Train the classifier with train_model.py to generate the test-set classification report and confusion matrix.")
    except Exception as e:
        st.error(f"Could not process this image: {e}")
else:
    st.info("Start by uploading a JPG, PNG, BMP or TIFF image. You can test all image-processing modules even before training the classifier.")
    st.markdown("**Supported analysis:** enhancement · FFT · segmentation · edges · morphology · GLCM · classification (after model training)")
st.divider()
st.caption("Academic demonstration. The classifier is trained for NEU-DET hot-rolled steel defect categories and should not be treated as a universal inspection system.")
