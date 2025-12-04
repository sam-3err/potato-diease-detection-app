import tensorflow as tf
import numpy as np
import os

# Load model once
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "potato_model.h5")
model = tf.keras.models.load_model(MODEL_PATH)

# Make sure class order matches your training dataset
class_names = ['Early Blight', 'Late Blight', 'Healthy']

def predict_disease(img_path):
    # 1️⃣ Load image
    img = tf.keras.utils.load_img(
        img_path,
        target_size=(256, 256)  # same as IMAGE_SIZE during training
    )
    
    # 2️⃣ Convert to array
    img = tf.keras.utils.img_to_array(img)
    
    # 3️⃣ Expand dims to make batch of 1
    img = np.expand_dims(img, axis=0)
    
    # ⚠️ DO NOT divide by 255, because model already has Rescaling layer
    
    # 4️⃣ Predict
    prediction = model.predict(img)
    
    # 5️⃣ Get class index with highest probability
    class_idx = np.argmax(prediction, axis=1)[0]
    
    # Optional: confidence percentage
    confidence = prediction[0][class_idx]
    
    return f"{class_names[class_idx]} ({confidence*100:.2f}%)"
