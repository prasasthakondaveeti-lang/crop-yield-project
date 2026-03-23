from flask import Flask, request, jsonify, render_template
import numpy as np
import logging
import os
import tensorflow as tf
import shap
import joblib
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer
from deep_translator import GoogleTranslator
from gtts import gTTS
import base64
import io

# =============================
# APP SETUP
# =============================

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# =============================
# LOAD DATASETS
# =============================

crop_df = pd.read_csv(os.path.join(BASE_DIR,"Crop_recommendation.csv"))
yield_df = pd.read_csv(os.path.join(BASE_DIR,"Yield Forecasting Data.csv"))

# =============================
# LOAD MODELS
# =============================

crop_model = tf.keras.models.load_model(
    os.path.join(BASE_DIR,"crop_ann.h5"),
    compile=False
)

crop_scaler = joblib.load(os.path.join(BASE_DIR,"crop_scaler.pkl"))
crop_label_encoder = joblib.load(os.path.join(BASE_DIR,"crop_label_encoder.pkl"))

# =============================
# CUSTOM ATTENTION LAYER
# =============================

class AttentionLayer(tf.keras.layers.Layer):

    def build(self,input_shape):
        self.W=self.add_weight(shape=(input_shape[-1],1),initializer="normal")
        self.b=self.add_weight(shape=(input_shape[1],1),initializer="zeros")
        super().build(input_shape)

    def call(self,x):
        e=tf.keras.backend.tanh(tf.keras.backend.dot(x,self.W)+self.b)
        a=tf.keras.backend.softmax(e,axis=1)
        return tf.keras.backend.sum(x*a,axis=1)

yield_model = tf.keras.models.load_model(
    os.path.join(BASE_DIR,"yield_cnn_bilstm_attention.h5"),
    custom_objects={"AttentionLayer":AttentionLayer},
    compile=False
)

yield_scaler = joblib.load(os.path.join(BASE_DIR,"yield_scaler.pkl"))
area_encoder = joblib.load(os.path.join(BASE_DIR,"area_encoder.pkl"))
item_encoder = joblib.load(os.path.join(BASE_DIR,"item_encoder.pkl"))

logger.info("Models Loaded Successfully")

# =============================
# LIME EXPLAINER (CROP)
# =============================

feature_names_crop = ["N","P","K","temperature","humidity","ph","rainfall"]

crop_background_scaled = crop_scaler.transform(
    crop_df[feature_names_crop].values
)

lime_explainer = LimeTabularExplainer(
    training_data=crop_background_scaled,
    feature_names=feature_names_crop,
    class_names=crop_label_encoder.classes_,
    mode="classification"
)

# =============================
# SHAP EXPLAINER (YIELD)
# =============================

yield_sample = yield_df.sample(50, random_state=42)

area_bg = area_encoder.transform(yield_sample["Area"])
item_bg = item_encoder.transform(yield_sample["Item"])

background_data = np.column_stack([
    yield_sample["average_rain_fall_mm_per_year"].astype(float).values,
    yield_sample["pesticides_tonnes"].astype(float).values,
    yield_sample["avg_temp"].astype(float).values,
    area_bg.astype(int),
    item_bg.astype(int)
])

def yield_model_wrapper(X):

    numeric_list=[]
    area_list=[]
    item_list=[]

    for row in X:

        rainfall,pesticides,temp,area,item=row

        numeric=np.array([[rainfall,pesticides,temp]])
        numeric_scaled=yield_scaler.transform(numeric)

        numeric_scaled=np.repeat(numeric_scaled,5,axis=0)
        numeric_scaled=numeric_scaled.reshape(1,5,3)

        numeric_list.append(numeric_scaled[0])
        area_list.append([int(area)])
        item_list.append([int(item)])

    numeric_list=np.array(numeric_list,dtype=np.float32)
    area_list=np.array(area_list,dtype=np.int32)
    item_list=np.array(item_list,dtype=np.int32)

    return yield_model.predict([numeric_list,area_list,item_list])

shap_explainer = shap.KernelExplainer(yield_model_wrapper, background_data)

# =============================
# TRANSLATION
# =============================

def translate_text(text,language):

    if language=="English":
        return text

    try:
        return GoogleTranslator(source="auto",target=language).translate(text)
    except:
        return text

# =============================
# TEXT TO SPEECH
# =============================

@app.route("/text_to_speech",methods=["POST"])
def text_to_speech():

    data=request.get_json()
    text=data.get("text","")

    if text=="":
        return jsonify({"audio":""})

    tts=gTTS(text=text,lang="en")

    audio_bytes=io.BytesIO()
    tts.write_to_fp(audio_bytes)
    audio_bytes.seek(0)

    audio_base64=base64.b64encode(audio_bytes.read()).decode("utf-8")

    return jsonify({"audio":audio_base64})

# =============================
# HOME
# =============================

@app.route("/")
def home():
    return render_template("index.html")

# =============================
# DROPDOWN DATA
# =============================

@app.route("/get_dropdown_data")
def get_dropdown_data():

    areas = sorted(yield_df["Area"].unique().tolist())
    items = sorted(yield_df["Item"].unique().tolist())

    return jsonify({
        "areas": areas,
        "items": items
    })

# =============================
# CROP PREDICTION (RESTORED)
# =============================

@app.route("/predict_crop",methods=["POST"])
def predict_crop():

    data=request.get_json()
    language=data.get("language","English")

    N=float(data["N"])
    P=float(data["P"])
    K=float(data["K"])
    temp=float(data["temperature"])
    humidity=float(data["humidity"])
    ph=float(data["ph"])
    rain=float(data["rainfall"])

    features=np.array([[N,P,K,temp,humidity,ph,rain]])

    scaled=crop_scaler.transform(features)

    prediction=crop_model.predict(scaled)

    crop_index=np.argmax(prediction)
    crop_name=crop_label_encoder.inverse_transform([crop_index])[0]

    exp=lime_explainer.explain_instance(
        scaled[0],
        crop_model.predict,
        num_features=3
    )

    important_features=[feature for feature,_ in exp.as_list()]

    explanation_parts=[]

    for f in important_features:

        if "rainfall" in f:
            explanation_parts.append("Adequate rainfall provides sufficient water for crop growth.")

        if "temperature" in f:
            explanation_parts.append("Suitable temperature supports healthy plant development.")

        if "ph" in f:
            explanation_parts.append("Balanced soil pH improves nutrient absorption.")

        if "humidity" in f:
            explanation_parts.append("Good humidity maintains proper moisture for plant growth.")

        if "N" in f:
            explanation_parts.append("Nitrogen promotes strong leaf and stem development.")

        if "P" in f:
            explanation_parts.append("Phosphorus supports root development and energy transfer.")

        if "K" in f:
            explanation_parts.append("Potassium improves plant strength and disease resistance.")

    explanation=" ".join(explanation_parts)

    explanation=f"{crop_name.capitalize()} is suitable to grow under these soil and climate conditions because {explanation}"

    explanation=translate_text(explanation,language)

    return jsonify({
        "recommended_crop":crop_name,
        "explanation":explanation
    })

# =============================
# YIELD PREDICTION
# =============================

@app.route("/predict_yield",methods=["POST"])
def predict_yield():

    data=request.get_json()
    language=data.get("language","English")

    rainfall=float(data["average_rainfall"])
    pesticides=float(data["pesticides"])
    temp=float(data["avg_temp"])

    country=data["area"]
    crop=data["item"]

    numeric=np.array([[rainfall,pesticides,temp]])

    numeric_scaled=yield_scaler.transform(numeric)

    numeric_scaled=np.repeat(numeric_scaled,5,axis=0)
    numeric_scaled=numeric_scaled.reshape(1,5,3)

    area_encoded=area_encoder.transform([country])
    item_encoded=item_encoder.transform([crop])

    area_encoded=np.array(area_encoded).reshape(-1,1)
    item_encoded=np.array(item_encoded).reshape(-1,1)

    prediction=yield_model.predict([numeric_scaled,area_encoded,item_encoded])

    predicted_value=float(prediction[0][0])
    predicted_tons = predicted_value / 10000

    input_for_shap=np.array([[rainfall,pesticides,temp,
                              int(area_encoded[0][0]),
                              int(item_encoded[0][0])]])

    shap_values=shap_explainer.shap_values(input_for_shap)

    impacts = shap_values[0].flatten()

    feature_impacts = {
        "Rainfall": impacts[0],
        "Pesticide usage": impacts[1],
        "Temperature": impacts[2]
    }

    total = sum(abs(v) for v in feature_impacts.values())
    normalized = {k: v/total for k,v in feature_impacts.items()}

    positive=[k for k,v in normalized.items() if v>0]
    negative=[k for k,v in normalized.items() if v<0]

    explanation=""

    if positive:
        explanation+=f"{', '.join(positive)} contribute positively to crop growth. "

    if negative:
        explanation+=f"{', '.join(negative)} slightly reduce productivity. "

    explanation+=f"These environmental conditions together lead to the predicted yield of {round(predicted_tons,2)} tons per hectare for {crop} in {country}."

    explanation=translate_text(explanation,language)

    return jsonify({
        "predicted_yield": round(predicted_tons,2),
        "explanation": explanation
    })

# =============================
# RUN
# =============================

if __name__=="__main__":
    app.run(debug=True)