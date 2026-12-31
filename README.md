# Automated Plant Disease Detection

Deep-learning plant leaf classification using EfficientNetB0, TensorFlow/Keras,
scikit-learn, OpenCV, and Streamlit.

## 1. Requirements
- Python 3.10 or 3.11 recommended
- Internet connection during first training run (to download ImageNet weights)
- PlantVillage dataset from Kaggle:
  https://www.kaggle.com/datasets/emmarex/plantdisease

## 2. Install
```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use:
```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```
Then run commands using `.\venv\Scripts\python.exe` instead of `python`.

## 3. Add the dataset
Extract PlantVillage so the class folders containing images are somewhere inside:
`dataset/original/`

For example:
`dataset/original/PlantVillage/Tomato___Early_blight/image1.jpg`

Do not manually create train/valid/test. The split script creates them.

## 4. Split the dataset
```powershell
python split_dataset.py
```
This makes 70% training, 15% validation and 15% testing folders per class.

## 5. Train
```powershell
python train.py
```
The script trains a transfer-learning EfficientNetB0 classifier and saves:
- `models/plant_disease_model.keras`
- `models/class_names.json`

Training time depends on your computer/GPU.

## 6. Evaluate
```powershell
python evaluate.py
```
The test accuracy, classification report and confusion matrix are produced.
The confusion matrix is saved to `outputs/confusion_matrix.png`.

## 7. Run the web application
```powershell
python -m streamlit run app.py
```
Open the local URL printed in the terminal, usually:
`http://localhost:8501`

Upload a JPG/PNG leaf image and press **Detect Disease**.

## Notes
- EfficientNetB0 expects RGB pixel values in the 0-255 range; its Keras model
  includes the appropriate rescaling.
- Results depend on dataset quality, split, training time and hardware.
- A high confidence score is not proof of a correct diagnosis. Confirm with an
  agricultural expert before applying pesticides or other treatments.
