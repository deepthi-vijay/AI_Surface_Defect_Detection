from pathlib import Path
import cv2, joblib, numpy as np
from skimage.feature import hog, graycomatrix, graycoprops
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path("data/raw/NEU-DET")
MODEL_OUT = Path("models/defect_classifier.joblib")
RESULTS = Path("results")
VALID_CLASSES = {"crazing","inclusion","patches","pitted_surface","rolled-in_scale","scratches"}
EXTS = {".jpg",".jpeg",".png",".bmp",".tif",".tiff"}

def class_from_path(p):
    for parent in p.parents:
        name = parent.name.lower().replace(" ","_")
        if name in VALID_CLASSES:
            return name
    return None

def features(bgr):
    gray_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray_full, (64,64))
    hv = hog(gray, orientations=9, pixels_per_cell=(8,8), cells_per_block=(2,2), feature_vector=True)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hsv = cv2.resize(hsv, (128,128))
    color = []
    for ch, bins, rng in [(0,8,[0,180]),(1,8,[0,256]),(2,8,[0,256])]:
        h = cv2.calcHist([hsv],[ch],None,[bins],rng).flatten()
        color.extend((h/(h.sum()+1e-8)).tolist())
    small = cv2.resize(gray_full,(128,128))
    q = (small//16).astype(np.uint8)
    g = graycomatrix(q, distances=[1], angles=[0,np.pi/4,np.pi/2,3*np.pi/4], levels=16, symmetric=True, normed=True)
    tex=[]
    for prop in ["contrast","dissimilarity","homogeneity","energy","correlation","ASM"]:
        tex.extend(graycoprops(g,prop).flatten().tolist())
    return np.hstack([hv,color,tex])

def main():
    if not ROOT.exists():
        raise SystemExit(f"Dataset folder not found: {ROOT.resolve()}")
    paths = [p for p in ROOT.rglob("*") if p.is_file() and p.suffix.lower() in EXTS and class_from_path(p)]
    if not paths:
        raise SystemExit("No labelled class folders found. Expected folders named crazing, inclusion, patches, pitted_surface, rolled-in_scale and scratches.")
    X=[]; y=[]; bad=0
    for i,p in enumerate(paths,1):
        im=cv2.imread(str(p),cv2.IMREAD_COLOR)
        if im is None: bad+=1; continue
        X.append(features(im)); y.append(class_from_path(p))
        if i%100==0: print(f"Processed {i}/{len(paths)} images...")
    X=np.asarray(X); y=np.asarray(y)
    print("\nClass counts:\n",pd.Series(y).value_counts().sort_index())
    if len(set(y)) < 2: raise SystemExit("At least two labelled classes are required.")
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.20,random_state=42,stratify=y)
    model=make_pipeline(StandardScaler(),SVC(kernel="rbf",C=10,gamma="scale",probability=True,random_state=42))
    model.fit(Xtr,ytr)
    pred=model.predict(Xte)
    print("\nTest accuracy:",round(accuracy_score(yte,pred)*100,2),"%")
    print("\nClassification report:\n",classification_report(yte,pred,zero_division=0))
    print("\nConfusion matrix:\n",confusion_matrix(yte,pred,labels=model.classes_))
    MODEL_OUT.parent.mkdir(exist_ok=True); RESULTS.mkdir(exist_ok=True)
    joblib.dump(model,MODEL_OUT)
    report=classification_report(yte,pred,output_dict=True,zero_division=0)
    pd.DataFrame(report).transpose().to_csv(RESULTS/"classification_report.csv")
    cm=confusion_matrix(yte,pred,labels=model.classes_)
    fig,ax=plt.subplots(figsize=(8,6)); im=ax.imshow(cm,cmap="Blues")
    ax.set_xticks(range(len(model.classes_)),model.classes_,rotation=45,ha="right")
    ax.set_yticks(range(len(model.classes_)),model.classes_)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("Confusion Matrix")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]): ax.text(j,i,str(cm[i,j]),ha="center",va="center")
    fig.colorbar(im); fig.tight_layout(); fig.savefig(RESULTS/"confusion_matrix.png",dpi=160)
    print(f"\nSaved model: {MODEL_OUT}")
    print("Saved evaluation files in results/.")
    if bad: print("Unreadable images skipped:",bad)

if __name__=="__main__":
    main()
