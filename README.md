# Deepfake Face Detection App

A Streamlit app that runs your trained ensemble (CNN + DCT + Patch-CNN + Random Forest)
on uploaded images, with single-image and batch modes.

## 1. Folder structure

Place the app files like this:

```
deepfake_app/
├── app.py
├── requirements.txt
└── models/
    ├── cnn_resnet50.pth
    ├── dct_logistic_model.pkl
    └── rf_3model.pkl
```

## 2. Get the model files from your Colab notebook

In your notebook these were saved/downloaded as:

| Notebook file               | Rename to (in `models/`)     |
|------------------------------|-------------------------------|
| `cnn_resnet50_epoch1.pth`    | `cnn_resnet50.pth`             |
| `dct_logistic_model.pkl`     | `dct_logistic_model.pkl`       |
| `rf_3model.pkl`               | `rf_3model.pkl`                |

If you used `files.download(...)` in Colab, the files will be in your browser's
Downloads folder — just move/rename them into `models/`.

## 3. Install dependencies

```bash
cd deepfake_app
python -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate
pip install -r requirements.txt
```

> Note: `facenet-pytorch` is only used for the optional face-detection box overlay.
> If it fails to install on your platform, you can remove it from `requirements.txt`
> and the app will still run analysis — it just disables the face-box preview
> (the sidebar will show a ❌ next to "Face detector").

## 4. Run the app

```bash
streamlit run app.py
```

This opens the app in your browser, normally at `http://localhost:8501`.

## 5. Using the app

- **🔍 Single Image** — upload one image, see the face-detection overlay,
  click "Analyze Image" to get the REAL/FAKE verdict, per-model probability
  breakdown, and a downloadable JSON report.
- **📁 Batch Analysis** — upload many images at once, get a results table and a
  downloadable CSV summary.
- **ℹ️ About the models** — explains the 4-stage pipeline and shows the
  validation metrics captured during training, plus your session's history.

You can adjust the **decision threshold** in the sidebar (default 0.5) to make
the detector more or less aggressive about flagging images as FAKE.

## Notes / limitations

- The CNN expects roughly face-centric or similar-domain images to the training
  set (`deepfake-vs-real-20k`); performance on very different image types may
  be lower (see the cross-dataset test in your notebook on the 140k real/fake
  faces dataset).
- Treat predictions as a decision aid, not ground truth — no deepfake detector
  is perfect, and adversarial or heavily compressed images can fool any of the
  three sub-models.
