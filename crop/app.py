import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image
import json
 
# -------------------------------
# Load class indices (0–37 mapping)
# -------------------------------
with open("class_indices.json", "r") as f:
    idx_to_class = json.load(f)
disease_tips = {
    "Apple___Apple_scab": "1. Remove and destroy infected leaves and fruits.\n2. Apply fungicides like Captan or Mancozeb regularly.\n3. Prune trees to improve air circulation.\n4. Avoid overhead watering to reduce leaf wetness.",
    "Apple___Black_rot": "1. Prune and destroy infected branches and fruits.\n2. Apply fungicides such as copper or mancozeb.\n3. Remove mummified fruits from trees and ground.\n4. Ensure proper spacing between trees for airflow.",
    "Apple___Cedar_apple_rust": "1. Remove nearby juniper (cedar) trees if possible.\n2. Apply fungicides during spring before leaf spots appear.\n3. Monitor weather; wet conditions increase disease risk.\n4. Remove infected leaves promptly.",
    "Apple___healthy": "1. No disease detected. Maintain regular care.\n2. Water properly and fertilize as needed.\n3. Inspect leaves weekly for early signs of disease.",
    "Blueberry___healthy": "1. No disease detected. Keep soil well-drained.\n2. Mulch around plants to retain moisture.\n3. Prune annually to improve sunlight and airflow.",
    "Cherry_(including_sour)___Powdery_mildew": "1. Improve air circulation by pruning.\n2. Avoid overhead irrigation.\n3. Apply sulfur-based fungicides early in the season.\n4. Remove infected leaves and branches promptly.",
    "Cherry_(including_sour)___healthy": "1. No disease detected. Maintain regular pruning and watering.\n2. Monitor for pests and diseases.",
    "Corn_(maize)___Cercospora_leaf_spot_Gray_leaf_spot": "1. Rotate crops to reduce pathogen buildup.\n2. Apply fungicides like mancozeb if needed.\n3. Remove crop residues after harvest.\n4. Use resistant maize varieties if available.",
    "Corn_(maize)___Common_rust_": "1. Plant resistant varieties.\n2. Apply fungicides early if rust appears.\n3. Avoid planting near heavily infected fields.\n4. Monitor weekly during wet conditions.",
    "Corn_(maize)___Northern_Leaf_Blight": "1. Remove infected debris.\n2. Apply fungicides early in the season.\n3. Maintain proper plant spacing.\n4. Rotate crops to reduce disease pressure.",
    "Corn_(maize)___healthy": "1. No disease detected. Ensure proper watering and fertilization.\n2. Monitor plants for early signs of infection.",
    "Grape___Black_rot": "1. Prune and destroy infected shoots and leaves.\n2. Apply copper-based fungicides during spring.\n3. Remove mummified berries from vines and ground.\n4. Maintain proper canopy management for airflow.",
    "Grape___Esca_(Black_Measles)": "1. Remove and destroy infected wood.\n2. Avoid excessive pruning during wet conditions.\n3. Maintain good canopy ventilation.\n4. Consider using fungicide treatments during active growth.",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": "1. Remove infected leaves.\n2. Apply fungicides like copper hydroxide or mancozeb.\n3. Ensure leaves dry quickly by pruning for sunlight.\n4. Rotate crops in vineyards if possible.",
    "Grape___healthy": "1. No disease detected. Monitor for pests and maintain canopy ventilation.\n2. Apply balanced fertilization.",
    "Orange___Haunglongbing_(Citrus_greening)": "1. Remove infected trees immediately.\n2. Control psyllid vectors using insecticides.\n3. Avoid moving infected plants.\n4. Maintain plant nutrition to reduce stress.",
    "Peach___Bacterial_spot": "1. Apply copper-based sprays.\n2. Remove infected leaves and fruits.\n3. Avoid working in wet conditions to prevent spread.\n4. Ensure proper spacing and pruning for airflow.",
    "Peach___healthy": "1. No disease detected. Monitor plants regularly.\n2. Maintain proper irrigation and pruning.",
    "Pepper,_bell___Bacterial_spot": "1. Apply copper sprays every 7–10 days.\n2. Remove infected leaves and fruits.\n3. Avoid overhead watering.\n4. Rotate crops to prevent pathogen buildup.",
    "Pepper,_bell___healthy": "1. No disease detected. Keep soil well-drained and fertilize as needed.\n2. Monitor for pests and disease symptoms.",
    "Potato___Early_blight": "1. Remove and destroy infected leaves.\n2. Apply fungicides like chlorothalonil or mancozeb.\n3. Ensure proper spacing for airflow.\n4. Rotate crops annually.",
    "Potato___Late_blight": "1. Use resistant varieties.\n2. Apply fungicides such as metalaxyl + mancozeb.\n3. Remove infected plants immediately.\n4. Avoid overhead irrigation to reduce wet leaves.",
    "Potato___healthy": "1. No disease detected. Maintain soil health and proper watering.\n2. Monitor plants regularly for early signs of blight.",
    "Raspberry___healthy": "1. No disease detected. Prune old canes and remove debris.\n2. Ensure proper irrigation and spacing.",
    "Soybean___healthy": "1. No disease detected. Rotate crops and maintain soil fertility.\n2. Monitor plants for leaf spots and pests.",
    "Squash___Powdery_mildew": "1. Improve airflow by spacing plants.\n2. Apply sulfur or potassium bicarbonate sprays.\n3. Remove infected leaves.\n4. Water at the base, not overhead.",
    "Strawberry___Leaf_scorch": "1. Remove infected leaves.\n2. Apply copper-based fungicides early.\n3. Avoid working in wet conditions.\n4. Ensure proper spacing and airflow.",
    "Strawberry___healthy": "1. No disease detected. Mulch plants and water at the base.\n2. Monitor for pests and disease symptoms.",
    "Tomato___Bacterial_spot": "1. Apply copper sprays regularly.\n2. Avoid overhead watering.\n3. Remove infected leaves and fruits.\n4. Rotate crops annually.",
    "Tomato___Early_blight": "1. Remove infected leaves.\n2. Apply chlorothalonil or mancozeb fungicides.\n3. Space plants for good airflow.\n4. Monitor regularly during wet weather.",
    "Tomato___Late_blight": "1. Use resistant varieties.\n2. Apply fungicides like mancozeb or metalaxyl.\n3. Remove infected plants immediately.\n4. Avoid overhead irrigation.",
    "Tomato___Leaf_Mold": "1. Improve ventilation in greenhouses.\n2. Apply copper hydroxide sprays.\n3. Avoid wetting leaves.\n4. Remove infected leaves promptly.",
    "Tomato___Septoria_leaf_spot": "1. Remove infected leaves and destroy them.\n2. Apply fungicides every 7–10 days.\n3. Maintain good airflow and spacing.\n4. Avoid working when foliage is wet.",
    "Tomato___Spider_mites_Two-spotted_spider_mite": "1. Apply miticides or insecticidal soap.\n2. Introduce predatory mites if feasible.\n3. Avoid plant stress from drought.\n4. Spray lower leaves where mites hide.",
    "Tomato___Target_Spot": "1. Remove infected leaves.\n2. Apply fungicides like chlorothalonil or mancozeb.\n3. Space plants for better airflow.\n4. Rotate crops each season.",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "1. Control whitefly vectors using insecticides.\n2. Remove and destroy infected plants.\n3. Use reflective mulch to repel insects.\n4. Avoid planting near infected crops.",
    "Tomato___Tomato_mosaic_virus": "1. Remove infected plants immediately.\n2. Disinfect tools between uses.\n3. Avoid tobacco products near crops.\n4. Plant resistant varieties if available.",
    "Tomato___healthy": "1. No disease detected. Maintain proper watering, fertilization, and monitor for pests."
}

# -------------------------------
# Define model (ResNet18 as trained)
# -------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = models.resnet18(pretrained=False)
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, len(idx_to_class))  # 38 classes
model.load_state_dict(torch.load("models/crop_model.pth", map_location=device))
model.to(device)
model.eval()

# -------------------------------
# Image preprocessing
# -------------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# -------------------------------
# Streamlit UI
# -------------------------------
st.title("🌱 Plant Disease Detection")
st.write("Upload a leaf image and the model will predict the disease.")

uploaded_file = st.file_uploader("Choose a leaf image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Load image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Preprocess
    img = transform(image).unsqueeze(0).to(device)

    # Prediction
    with torch.no_grad():
        outputs = model(img)
        _, preds = torch.max(outputs, 1)
        predicted_class = idx_to_class[str(preds.item())]

    # Show result
    st.success(f"✅ Predicted Disease: **{predicted_class}**")
# Show tips for the predicted disease
    tip = disease_tips.get(predicted_class, "No tips available for this disease.")
    st.info(f"💡 Tips: {tip}")
