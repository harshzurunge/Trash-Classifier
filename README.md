
# 🗑️ Trash Classification System

A deep learning–based **Trash Classification System** that classifies waste images into categories for better recycling and waste management.  
The system uses a **PyTorch EfficientNet-B3 model** trained on a custom trash dataset and is served via a **Flask backend** with a simple **HTML/CSS frontend**.

---

## 🚀 Features
- ✅ Classifies trash images into multiple categories (e.g., paper, plastic, glass, metal, etc.)
- ✅ Pre-trained **EfficientNet-B3** with transfer learning
- ✅ Flask API for backend model inference
- ✅ Simple HTML/CSS frontend for user interaction
- ✅ Bad image handling (skips unreadable/corrupted images)

---

## 🛠️ Tech Stack
- **Deep Learning:** PyTorch, Torchvision
- **Model Architecture:** EfficientNet-B3 (fine-tuned)
- **Backend:** Flask (Python)
- **Frontend:** HTML, CSS
- **Dataset:** Trash Dataset Downloaded from kaggle with 15K trash images classified with 7 classes.

---

## 📂 Project Structure

```
Trash_Classifier_App/
│── trash_classifier.pth       # Model weights (.pth file)
│── static/                    # CSS, images
│── templates/                 # HTML templates
│── app.py                     # Flask backend
│── project2.py                # Training script (PyTorch)
│── requirements.txt           # Dependencies
│── README.md                  # Documentation
```

---

## ⚙️ Installation & Setup

### 1. Clone the repository
```bash
git clone https://github.com/harshzurunge/Trash-Classifier.git
cd Trash-Classifier
```

### 2. Create virtual environment (optional but recommended)
```bash
python -m venv venv
source venv/bin/activate   # On Mac/Linux
venv\Scripts\activate    # On Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Train the model (optional – pre-trained weights provided)
```bash
python train.py
```

### 5. Run the Flask app
```bash
python app.py
```

### 6. Open in browser
```
http://127.0.0.1:5000/
```

---

## 🧠 Model Details
- **Architecture:** EfficientNet-B3 (transfer learning from ImageNet)
- **Input Size:** 300x300
- **Optimizer:** AdamW
- **Loss Function:** CrossEntropyLoss
- **Epochs:** 15
- **Dataset:** Custom Trash Dataset (train/val/test split)

---

## 🔮 Future Improvements
- Add more classes (organic, e-waste, etc.)
- Deploy on **Heroku / Render / AWS**
- Add real-time camera input classification
- Improve UI with React/Bootstrap

---

## 👨‍💻 Author
Developed by **Harshwardhan Zurunge**
- GitHub: [harshzurunge](https://github.com/harshzurunge)
- LinkedIn: [Harshwardhan Zurunge](https://www.linkedin.com/in/harshwardhan-zurunge-b5b333257/)
