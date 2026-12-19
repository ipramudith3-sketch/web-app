# MobileNetV2 image classifier

[Open the Streamlit app](https://web-app-7zay62uzn459qmkhlssesk.streamlit.app/)

Upload a JPG or PNG image to see a preview, the top label and both class scores. The app accepts images up to 10 MB and 24 megapixels. Use images you have permission to upload.

## What the labels mean

The original model has two outputs. The labels in `class_names.json` are training folder names.

| Output | Label |
|---|---|
| 0 | `MY_data` |
| 1 | `sample_data` |

The model always chooses between these two labels. A high score does not establish that the image depicts a specific object. To classify other categories, train a model on the intended class folders and export its class names in the same order as the outputs.

## How inference works

The app corrects photo orientation, converts images to RGB, places transparent pixels over white, and resizes to 224 × 224. The saved model already rescales the input to the range −1 to 1. The app supplies raw pixel values and applies softmax once to the two output logits.

Keras runs the existing `model.keras` file through the OpenVINO CPU backend. No training data or external model downloads are required at runtime.

## Run locally

Use Python 3.12 and a fresh virtual environment. From the repository root, run

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On Streamlit Community Cloud, select the `main` branch and `app.py` as the entry point.

INTE 31063 · Artificial Intelligence practical
