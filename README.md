# ✍️ Handwritten Digit Recognition (Python + TensorFlow + Tkinter)

## 🧩 Overview
This project demonstrates a **Handwritten Digit Recognition System** that uses a **Convolutional Neural Network (CNN)** trained on the **MNIST dataset**.  
It allows users to draw digits (0–9) on a **Tkinter-based drawing pad**, and the trained model predicts the digit in real time.  
The goal is to build an interactive AI application that combines **deep learning** with a **user-friendly GUI**.

---

## 📚 Dataset: MNIST
The **MNIST dataset** is a collection of **70,000 grayscale images** of handwritten digits (0–9):  
- **Training Set:** 60,000 images  
- **Test Set:** 10,000 images  
- **Image Size:** 28×28 pixels  
- **Color Mode:** Grayscale (1 channel)  
- **Classes:** 10 (digits 0 through 9)

Each image represents a digit centered in a 28x28 pixel square.  
During training, pixel values are normalized to the range `[0, 1]` to improve model performance.

---

## 🧠 Model Architecture
The neural network used is a **Convolutional Neural Network (CNN)** built using **TensorFlow Keras**.  
It efficiently learns spatial hierarchies of features in images.

### 🏗️ Layers Overview
| Layer | Type | Filters/Units | Activation | Description |
|-------|------|----------------|-------------|--------------|
| 1 | Conv2D | 32 filters (3x3) | ReLU | Extracts local features |
| 2 | MaxPooling2D | (2x2) | - | Reduces spatial dimensions |
| 3 | Conv2D | 64 filters (3x3) | ReLU | Learns complex patterns |
| 4 | MaxPooling2D | (2x2) | - | Downsamples the feature maps |
| 5 | Flatten | - | - | Converts 2D maps into 1D vector |
| 6 | Dense | 128 units | ReLU | Fully connected layer |
| 7 | Dropout | 0.2 | - | Prevents overfitting |
| 8 | Dense | 10 units | Softmax | Output layer (probability distribution) |

---

## ⚙️ Training Details
- **Optimizer:** Adam  
- **Loss Function:** Categorical Crossentropy  
- **Metrics:** Accuracy  
- **Batch Size:** 128  
- **Epochs:** 5 (can be increased for higher accuracy)  
- **Validation Split:** 0.1  

The model typically achieves **98–99% accuracy** on the test set.

---

## 🧾 Evaluation
Once trained, the model is evaluated on the MNIST test set.  
The following metrics are observed:
- ✅ **Accuracy:** Measures percentage of correctly classified digits  
- 📉 **Loss:** Measures prediction error  
- 📊 **Confusion Matrix:** (Optional visualization) Shows misclassified digits  

---

## 🪶 Application (app.py)
The interactive drawing pad allows you to:
- Draw digits (0–9) on a **black canvas** using **white ink**
- Press **“Predict”** to see the recognized digit
- Press **“Clear”** to reset the canvas and draw again

### 🖼️ How It Works Internally
1. The drawing from the Tkinter canvas is captured as an image.  
2. The image is resized to **28×28**, converted to **grayscale**, and **inverted** (white digit on black background).  
3. The image is normalized and passed to the trained CNN model.  
4. The model predicts the digit and displays the result instantly.

---

## 💾 Model Saving and Loading
After training, the model is saved in `.keras` format for reuse:
```python
model.save('mnist_cnn_model.keras')
```
The application later loads the same model for predictions:
```python
model = tf.keras.models.load_model('mnist_cnn_model.keras')
```

---

## 🧑‍💻 Project Files Description

| File Name | Description |
|------------|-------------|
| **train_model.py** | Trains the CNN model using MNIST dataset and saves it as `mnist_cnn_model.keras`. |
| **evaluate_model.py** | Loads and evaluates the trained model on test data. Displays loss and accuracy. |
| **app.py** | Tkinter GUI application where the user can draw digits and the model predicts the number. |
| **README.md** | Documentation file (this file). |
| **mnist_cnn_model.keras** | Trained model file generated after training. |

---

## 🚀 How to Run the Project

### 1️⃣ Install Dependencies
```bash
pip install tensorflow pillow numpy opencv-python
```

### 2️⃣ Train the Model
```bash
python train_model.py
```

### 3️⃣ Evaluate the Model
```bash
python evaluate_model.py
```

### 4️⃣ Run the Application
```bash
python app.py
```

---

## 🧩 Directory Structure
```
mnist_app/
├── train_model.py
├── evaluate_model.py
├── app.py
├── mnist_cnn_model.keras
├── README.md
```

---

## 💡 Future Improvements
- 🧮 Add **digit confidence scores** (probability bar graph)  
- 🎨 Add **color drawing pad** and **brush size options**  
- 📈 Include **real-time accuracy tracker**  
- ☁️ Deploy app as a **web-based interface using Streamlit or Flask**  
- 📱 Make a **mobile version** using Kivy or React Native  

---

## 👨‍💻 Author
**Indronath Basu**  
💬 Passionate about AI, Computer Vision & Deep Learning  
📍 SRM Institute of Science and Technology, Kattankulathur  
🚀 Project: *Handwritten Digit Recognition using CNN + Tkinter*

---

## 🏁 Conclusion
This project combines the power of **Deep Learning (CNNs)** and **Python GUI (Tkinter)** to create a simple yet powerful **digit recognition system**.  
It demonstrates how AI can be seamlessly integrated into everyday interactive applications.
