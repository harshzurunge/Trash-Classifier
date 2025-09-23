from flask import Flask, render_template, request, jsonify
import torch
from torchvision import transforms, models
from PIL import Image
import os

app = Flask(__name__)

device = "cuda" if torch.cuda.is_available() else "cpu"

num_classes = 7
classes = [
    'cardboard', 'e-waste', 'glass', 'medical', 'metal', 'paper', 'plastic',
    'electrical cables', 'electronic chips', 'laptops', 'small appliances', 'smartphones',
    'gloves', 'masks', 'medicines', 'syringe', 'beverage cans'
]

model = models.resnet18(pretrained=False)
num_features = model.fc.in_features
model.fc = torch.nn.Linear(num_features, num_classes)
model.load_state_dict(torch.load("trash_classifier.pth"))
model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

def predict_image(img_path):
    img = Image.open(img_path).convert("RGB")
    img = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(img)
        _, predicted = torch.max(outputs, 1)
    return classes[predicted.item()]

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded.'})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file.'})
    
    save_path = os.path.join("uploads", file.filename)
    os.makedirs("uploads", exist_ok=True)
    file.save(save_path)
    
    predicted_class = predict_image(save_path)
    
    return jsonify({'predicted_class': predicted_class})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)


