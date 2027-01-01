import joblib
import numpy as np
import streamlit as st
from keras.utils import pad_sequences
from tensorflow import keras

st.set_page_config(page_title="Modèles Deep_Learning", layout="centered")

# ---------------------------------------------------------------
# REGISTRE DES 3 MODÈLES : adaptez les chemins et les paramètres marqués "ADAPTER"
# maxlen : (optionnel) longueur d'entrée ; sinon lue automatiquement dans le modèle
# padding : "pre" ou "post", comme à l'entraînement
# ---------------------------------------------------------------
MODELS = {
    "Analyse de sentiment (BiLSTM)": {
        "type": "sentiment",
        "path": "models/sentiment/b_lstm_best_light.keras",
        "tokenizer": "models/sentiment/tokenizer.pkl",
        "classes": ["Négatif", "Positif"],
        "padding": "pre",
    },
    "Autocomplétion français (LSTM)": {
        "type": "autocompletion",
        "path": "models/fr/modele_lstm_fr_light.keras",
        "tokenizer": "models/fr/tokenizer_fr.pkl",
        "padding": "pre",
    },
    "Autocomplétion wolof (LSTM)": {
        "type": "autocompletion",
        "path": "models/wo/modele_lstm_wlf_light.keras",
        "tokenizer": "models/wo/tokenizer_wlf.pkl",
        "padding": "pre",
    },
}


@st.cache_resource(show_spinner="Chargement du modèle...")
def load_model(path):
    return keras.models.load_model(path, compile=False)


@st.cache_resource
def load_tokenizer(path):
    return joblib.load(path)  # lit aussi bien les .pkl que les .joblib


def encode(tok, model, cfg, text):
    maxlen = cfg.get("maxlen") or model.input_shape[1]
    seq = tok.texts_to_sequences([text])
    return pad_sequences(seq, maxlen=maxlen, padding=cfg.get("padding", "pre"))


def top_words(model, tok, cfg, text, k):
    probs = model.predict(encode(tok, model, cfg, text), verbose=0)[0]
    out = []
    for i in np.argsort(probs)[::-1]:
        w = tok.index_word.get(int(i))
        if w:
            out.append((w, float(probs[i])))
        if len(out) == k:
            break
    return out


st.title("Modèles Deep_Learning")
choice = st.sidebar.selectbox("Choisissez un modèle", list(MODELS.keys()))
cfg = MODELS[choice]
model = load_model(cfg["path"])
tok = load_tokenizer(cfg["tokenizer"])

if cfg["type"] == "sentiment":
    text = st.text_area("Saisissez un texte")
    if st.button("Analyser") and text.strip():
        out = np.atleast_1d(model.predict(encode(tok, model, cfg, text), verbose=0)[0]).astype("float64")
        if len(out) == 1:  # sortie sigmoïde -> P(classe 1)
            out = np.array([1 - out[0], out[0]])
        best = int(np.argmax(out))
        st.success(f"Sentiment : **{cfg['classes'][best]}** ({out[best]:.1%})")
        st.bar_chart({c: float(p) for c, p in zip(cfg["classes"], out)})

else:  # autocomplétion
    key = f"text_{choice}"
    st.session_state.setdefault(key, "")

    def add_word(w):
        st.session_state[key] = (st.session_state[key] + " " + w).strip()

    text = st.text_area("Commencez à écrire", key=key)
    k = st.slider("Nombre de suggestions", 1, 10, 5)

    if text.strip():
        st.write("Suggestions (cliquez pour ajouter le mot) :")
        cols = st.columns(min(k, 5))
        for i, (w, p) in enumerate(top_words(model, tok, cfg, text, k)):
            cols[i % len(cols)].button(f"{w} ({p:.0%})", key=f"{key}_{i}", on_click=add_word, args=(w,))

        n = st.number_input("Nombre de mots à générer", 1, 30, 5)
        if st.button("Générer la suite"):
            gen = text
            for _ in range(int(n)):
                gen += " " + top_words(model, tok, cfg, gen, 1)[0][0]
            st.info(gen)
