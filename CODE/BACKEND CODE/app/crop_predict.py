import numpy as np
import joblib
import tensorflow as tf
from lime.lime_tabular import LimeTabularExplainer

# Load model and preprocessors
model = tf.keras.models.load_model("crop_ann.h5")
scaler = joblib.load("crop_scaler.pkl")
label_encoder = joblib.load("crop_label_encoder.pkl")

# Create dummy training data shape for LIME
dummy_data = np.random.rand(100, 7)

explainer = LimeTabularExplainer(
    training_data=dummy_data,
    feature_names=[
        "N", "P", "K", "Temperature",
        "Humidity", "pH", "Rainfall"
    ],
    class_names=label_encoder.classes_,
    mode="classification"
)

def predict_crop(input_data):
    # Scale
    scaled = scaler.transform([input_data])

    # Predict
    prediction = model.predict(scaled)
    predicted_class = np.argmax(prediction)
    crop_name = label_encoder.inverse_transform([predicted_class])[0]

    # LIME explanation
    exp = explainer.explain_instance(
        scaled[0],
        model.predict,
        num_features=7
    )

    explanation = exp.as_list()

    return crop_name, explanation
