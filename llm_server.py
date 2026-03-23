from flask import Flask, request, jsonify
from google import genai
import logging
import os

print("THIS IS THE CORRECT LLM FILE")

app = Flask(__name__)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ================================
# 🔐 SET YOUR AI STUDIO API KEY
# ================================
GEMINI_API_KEY = "AIzaSyDYjuwVmIaRvyoV6aO-rNLy1JG6bWDqLQU"

# Initialize Gemini Client
try:
    client = genai.Client(api_key=GEMINI_API_KEY)
    logger.info("Gemini client initialized successfully.")
except Exception as e:
    logger.error(f"Failed to initialize Gemini client: {e}")
    client = None


# ================================
# 🧠 GENERATE EXPLANATION ROUTE
# ================================
@app.route("/generate_explanation", methods=["POST"])
def generate_explanation():
    try:
        if client is None:
            return jsonify({
                "success": False,
                "error": "Gemini client not initialized."
            })

        data = request.get_json()

        if not data:
            return jsonify({
                "success": False,
                "error": "No JSON data received."
            })

        prediction_type = data.get("type")
        name = data.get("name")
        reasoning = data.get("reasoning")
        language = data.get("language", "English")

        if prediction_type == "crop":
            prompt = f"""
You are an agricultural expert.

The recommended crop is: {name}

Model feature contributions:
{reasoning}

Explain clearly in simple farmer-friendly {language}.
Avoid technical jargon.
Use plain text only.
"""

        elif prediction_type == "yield":
            prompt = f"""
You are an agricultural expert.

The predicted crop yield is: {name} tons per hectare.

Model feature contributions:
{reasoning}

Explain clearly in simple farmer-friendly {language}.
Avoid technical jargon.
Use plain text only.
"""

        else:
            return jsonify({
                "success": False,
                "error": "Invalid prediction type."
            })

        logger.info("Sending prompt to Gemini...")

        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt
        )

        if not response or not response.text:
            return jsonify({
                "success": False,
                "error": "Gemini returned empty response."
            })

        logger.info("Gemini response received successfully.")

        return jsonify({
            "success": True,
            "ai_explanation": response.text.strip()
        })

    except Exception as e:
        logger.exception("Gemini generation failed")
        return jsonify({
            "success": False,
            "error": str(e)
        })


# ================================
# 🚀 RUN SERVER
# ================================
if __name__ == "__main__":
    app.run(port=6000, debug=True)