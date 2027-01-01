import joblib
import numpy as np
import streamlit as st
from tensorflow import keras
from tensorflow.keras.preprocessing.sequence import pad_sequences

st.set_page_config(page_title="Examen Deep Learning", page_icon="🧠", layout="centered")

MODELS = {
    "Analyse de sentiment (BiLSTM)": {
        "type": "sentiment",
        "path": "models/sentiment/b_lstm_best_light.keras",
        "tokenizer": "models/sentiment/tokenizer.pkl",
        "classes": ["Négatif", "Positif"],
        "padding": "pre",
        "icone": "💬",
        "desc": "Classifie un texte en sentiment positif ou négatif grâce à un réseau BiLSTM bidirectionnel.",
        "exemple": "Exemple : « je vais bien » ou « ce film est vraiment nul »",
    },
    "Autocomplétion français (LSTM)": {
        "type": "autocompletion",
        "path": "models/fr/modele_lstm_fr_light.keras",
        "tokenizer": "models/fr/tokenizer_fr.pkl",
        "padding": "pre",
        "icone": "🇫🇷",
        "desc": "Prédit le mot suivant en français à partir du début de votre phrase, avec un réseau LSTM.",
        "exemple": "Exemple : commencez par « il était une »",
    },
    "Autocomplétion wolof (LSTM)": {
        "type": "autocompletion",
        "path": "models/wo/modele_lstm_wlf_light.keras",
        "tokenizer": "models/wo/tokenizer_wlf.pkl",
        "padding": "pre",
        "icone": "🇸🇳",
        "desc": "Prédit le mot suivant en wolof, entraîné sur un corpus de textes en langue wolof.",
        "exemple": "Exemple : commencez une phrase de votre corpus",
    },
}

# ---------------- Style ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;800&display=swap');
html, body, [class*="css"] { font-family: 'Poppins', sans-serif; }
.block-container { max-width: 880px; padding-top: 2rem; }
.bandeau { height: 6px; border-radius: 3px; margin-bottom: 1.4rem;
  background: linear-gradient(90deg, #00853F 0 33%, #FDEF42 33% 66%, #E31B23 66% 100%); }
.hero { text-align: center; margin-bottom: 1.6rem; }
.hero h1 { font-weight: 800; font-size: 2.3rem; margin-bottom: .2rem; color: #14532d; }
.hero p { color: #555; font-size: 1.02rem; }
.carte { background: #ffffff; border: 1px solid #e7e7e7; border-radius: 16px;
  padding: 1.3rem 1.5rem; box-shadow: 0 4px 18px rgba(0,0,0,.06); margin-bottom: 1.2rem; }
.carte h3 { margin: 0 0 .4rem 0; color: #14532d; }
.carte .desc { color: #555; margin: 0; }
.carte .exemple { color: #888; font-size: .88rem; font-style: italic; margin-top: .5rem; }
.resultat { text-align: center; padding: 1.4rem; border-radius: 16px; margin-top: 1rem; }
.resultat .label { font-size: 1.9rem; font-weight: 800; }
.resultat .conf { color: #555; }
.jauge { height: 14px; background: #eee; border-radius: 7px; overflow: hidden; margin-top: .8rem; }
.jauge > div { height: 100%; border-radius: 7px; transition: width .6s ease; }
.genere { background: #f0fdf4; border-left: 5px solid #00853F; border-radius: 10px;
  padding: 1rem 1.2rem; font-size: 1.05rem; margin-top: 1rem; }
.stButton > button { border-radius: 999px; border: 1.5px solid #00853F; color: #14532d;
  background: #f0fdf4; font-weight: 600; transition: all .15s ease; }
.stButton > button:hover { background: #00853F; color: white; border-color: #00853F; }
section[data-testid="stSidebar"] { background: #14532d; }
section[data-testid="stSidebar"] * { color: #ffffff !important; }
section[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] > div {
  background: #1b6b3a; border-color: #2e8b57; }
.pied { text-align: center; color: #999; font-size: .85rem; margin-top: 2.5rem; }
section[data-testid="stSidebar"] div[data-baseweb="select"] * {
  color: #14532d !important; }
section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
  background: #ffffff !important; border-color: #ffffff !important; }
.block-container { padding-top: 3.6rem; }
.stButton > button[kind="primary"] {
  background: #00853F; color: #ffffff; border-color: #00853F; }
.stButton > button[kind="primary"]:hover {
  background: #14532d; border-color: #14532d; }
</style>
""", unsafe_allow_html=True)

# ---------------- Logique (inchangée) ----------------
@st.cache_resource(show_spinner="Chargement du modèle...")
def load_model(path):
    return keras.models.load_model(path, compile=False)

@st.cache_resource
def load_tokenizer(path):
    return joblib.load(path)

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

# ---------------- Interface ----------------
st.markdown("""
<div class="hero">
  <h1>🧠 Examen Deep Learning</h1>
  <p>Trois modèles de réseaux de neurones récurrents : analyse de sentiment
     et autocomplétion en français et en wolof.</p>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("## 🎛️ Modèles")
choice = st.sidebar.radio("Choisissez un modèle", list(MODELS.keys()))
st.sidebar.markdown("---")
st.sidebar.markdown("**À propos**")
st.sidebar.markdown("Application réalisée dans le cadre de l'examen de Deep Learning. "
                    "Modèles LSTM et BiLSTM entraînés avec TensorFlow / Keras.")
cfg = MODELS[choice]

st.markdown(f"""
<div class="carte">
  <h3>{cfg['icone']} {choice}</h3>
  <p class="desc">{cfg['desc']}</p>
  <p class="exemple">{cfg['exemple']}</p>
</div>
""", unsafe_allow_html=True)

model = load_model(cfg["path"])
tok = load_tokenizer(cfg["tokenizer"])

if cfg["type"] == "sentiment":
    text = st.text_area("✍️ Saisissez un texte", height=110,
                        placeholder="Écrivez une phrase ici...")
    if st.button("Analyser le sentiment", type="primary") and text.strip():
        out = np.atleast_1d(model.predict(encode(tok, model, cfg, text), verbose=0)[0]).astype("float64")
        if len(out) == 1:
            out = np.array([1 - out[0], out[0]])
        best = int(np.argmax(out))
        positif = best == 1
        couleur = "#00853F" if positif else "#E31B23"
        fond = "#f0fdf4" if positif else "#fef2f2"
        emoji = "😊" if positif else "😞"
        st.markdown(f"""
        <div class="resultat" style="background:{fond};">
          <div class="label" style="color:{couleur};">{emoji} {cfg['classes'][best]}</div>
          <div class="conf">Confiance du modèle : {out[best]:.1%}</div>
          <div class="jauge"><div style="width:{out[best]*100:.1f}%; background:{couleur};"></div></div>
        </div>
        """, unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        c1.metric("😞 Négatif", f"{out[0]:.1%}")
        c2.metric("😊 Positif", f"{out[1]:.1%}")

else:
    key = f"text_{choice}"
    st.session_state.setdefault(key, "")

    def add_word(w):
        st.session_state[key] = (st.session_state[key] + " " + w).strip()

    text = st.text_area("✍️ Commencez à écrire", key=key, height=110,
                        placeholder="Commencez votre phrase...")
    k = st.slider("Nombre de suggestions", 1, 10, 5)

    if text.strip():
        st.markdown("**💡 Suggestions** (cliquez pour ajouter le mot)")
        cols = st.columns(min(k, 5))
        for i, (w, p) in enumerate(top_words(model, tok, cfg, text, k)):
            cols[i % len(cols)].button(f"{w} · {p:.0%}", key=f"{key}_{i}",
                                       on_click=add_word, args=(w,))
        n = st.number_input("Nombre de mots à générer", 1, 30, 5)
        if st.button("✨ Générer la suite", type="primary"):
            gen = text
            for _ in range(int(n)):
                gen += " " + top_words(model, tok, cfg, gen, 1)[0][0]
            st.markdown(f'<div class="genere">{gen}</div>', unsafe_allow_html=True)

st.markdown('<div class="pied">Examen Deep Learning · LSTM & BiLSTM · TensorFlow / Keras</div>',
            unsafe_allow_html=True)