# PlantGuard 🌿

## Robust Plant Disease Detection

PlantGuard is a Streamlit dashboard that predicts plant diseases from leaf images using a deep-learning image classification model.

Upload a leaf image and the dashboard displays:

- Predicted plant and disease
- Confidence score
- Top-five alternative predictions
- Disease description
- Supported class information
- GPU or CPU inference status

## Live Application

The application is deployed using Streamlit Community Cloud.

[Open PlantGuard Dashboard](YOUR_STREAMLIT_APP_URL)

Replace `YOUR_STREAMLIT_APP_URL` with your deployed Streamlit URL.

## Project Objective

Plant disease models often perform well on clean laboratory images but degrade on field photographs because of:

- Different lighting conditions
- Complex backgrounds
- Multiple leaves or objects
- Image blur and viewpoint changes
- Different cameras and image quality
- Domain differences between datasets

This project investigates robust plant disease classification under real-world conditions.

## Model

The deployed application uses a robust ResNet-18 model trained with:

- Class-balanced loss
- Image augmentation for lighting, scale, blur, and viewpoint variation
- Pretrained ImageNet features
- 39 plant-condition classes
- GPU acceleration when available
- CPU fallback on Streamlit Cloud

## Supported Plant Categories

The model supports classes from the following plant groups:

- Apple
- Blueberry
- Cherry
- Corn
- Grape
- Orange
- Peach
- Bell Pepper
- Potato
- Raspberry
- Soybean
- Squash
- Strawberry
- Tomato
- Background or no visible leaf

The dashboard contains a complete class guide with descriptions for every supported class.

## Research Results

The model was evaluated on both the source dataset and PlantDoc field-style images.

| Evaluation | Robust Model |
|---|---:|
| Source holdout macro-F1 | 99.40% |
| PlantDoc open-head macro-F1 | 18.49% |
| PlantDoc strict shared-class macro-F1 | 20.59% |

The lower PlantDoc score demonstrates the difficulty of cross-domain plant disease recognition. It also highlights why evaluation on field-like images is important instead of reporting only laboratory-style accuracy.

## Repository Structure

```text
plant-disease-robustness/
├── app.py
├── requirements.txt
├── README.md
├── .streamlit/
│   └── config.toml
├── src/
│   └── modeling.py
└── runs/
    └── robust/
        └── best.pt
```

## Run Locally

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
cd YOUR_REPOSITORY
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Linux or WSL:

```bash
source .venv/bin/activate
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Start the dashboard:

```bash
python -m streamlit run app.py
```

Open:

```text
http://localhost:8501
```

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. Open [Streamlit Community Cloud](https://share.streamlit.io).
3. Select the GitHub repository.
4. Select the `main` branch.
5. Set the main file to `app.py`.
6. Click **Deploy**.

Streamlit automatically installs the packages listed in `requirements.txt`.

## Recommended Image Quality

For better predictions, upload an image with:

- One clearly visible leaf
- Good lighting
- Minimal background
- Visible disease symptoms
- Limited blur
- Sufficient image resolution

## Important Limitation

The model predicts only among its 39 trained classes. If an uploaded image contains an unseen plant species or disease, the model may still assign it to the closest known class.

Therefore, predictions should be treated as an academic research demonstration and not as professional agricultural advice.

## Technology Stack

- Python
- PyTorch
- Torchvision
- ResNet-18
- Pillow
- Streamlit
- Scikit-learn
- CUDA GPU support when available

## License

This project is intended for academic and educational use.
