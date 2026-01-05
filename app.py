from flask import Flask, request, jsonify
import random
import json
import pickle
import numpy as np
import nltk
from nltk.stem import WordNetLemmatizer
import tensorflow as tf
import os

# ==============================
# NLTK DOWNLOAD (WAJIB UNTUK CLOUD)
# ==============================
nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("wordnet")

# ==============================
# FLASK APP
# ==============================
app = Flask(__name__)

# ==============================
# LOAD DATA & MODEL
# ==============================
lemmatizer = WordNetLemmatizer()

with open("intents.json", "r", encoding="utf-8") as f:
    intents = json.load(f)

with open("words.pkl", "rb") as f:
    words = pickle.load(f)

with open("classes.pkl", "rb") as f:
    classes = pickle.load(f)

model = tf.keras.models.load_model(
    "Catering_Customer_service_chatbot.keras",
    compile=False
)

# ==============================
# CONTEXT MEMORY
# ==============================
context = {}

# ==============================
# NLP FUNCTIONS
# ==============================
def clean_up_sentence(sentence):
    sentence_words = nltk.word_tokenize(sentence)
    return [lemmatizer.lemmatize(word.lower()) for word in sentence_words]

def bag_of_words(sentence):
    sentence_words = clean_up_sentence(sentence)
    bag = [0] * len(words)
    for w in sentence_words:
        for i, word in enumerate(words):
            if word == w:
                bag[i] = 1
    return np.array(bag)

def predict_class(sentence):
    bow = bag_of_words(sentence)
    res = model.predict(np.array([bow]), verbose=0)[0]

    ERROR_THRESHOLD = 0.25
    results = [[i, r] for i, r in enumerate(res) if r > ERROR_THRESHOLD]
    results.sort(key=lambda x: x[1], reverse=True)

    return [
        {"intent": classes[r[0]], "probability": float(r[1])}
        for r in results
    ]

def get_response(intents_list, intents_json, user_id="user"):
    if not intents_list:
        return "Maaf, saya belum memahami pertanyaan Anda."

    tag = intents_list[0]["intent"]

    for intent in intents_json["intents"]:
        if intent["tag"] == tag:

            # Context filter
            if "context_filter" in intent:
                if user_id not in context:
                    return "Maaf, saya belum memahami pertanyaan Anda."
                if intent["context_filter"] != context[user_id]:
                    return "Maaf, saya belum memahami pertanyaan Anda."

            # Context set
            if "context_set" in intent:
                context[user_id] = intent["context_set"]

            return random.choice(intent["responses"])

    return "Maaf, saya belum memahami pertanyaan Anda."

# ==============================
# ROUTES
# ==============================
@app.route("/")
def index():
    return jsonify({"status": "Chatbot backend is running 🚀"})

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    message = data.get("message", "")

    if not message:
        return jsonify({"response": "Pesan kosong."})

    intents_pred = predict_class(message)
    reply = get_response(intents_pred, intents)

    return jsonify({"response": reply})

# ==============================
# RUN SERVER
# ==============================
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
