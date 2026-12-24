"""Web app. Run with:  streamlit run app.py"""

from pathlib import Path

import streamlit as st

from leaf.gradcam import grad_cam, overlay
from leaf.models import load_model
from leaf.predict import DEFAULT_MODEL, open_image, predict

UNSURE_BELOW = 0.6
EXAMPLES = {p.stem.replace("_", " ").capitalize(): p for p in sorted(Path("examples").glob("*.jpg"))}

st.set_page_config(page_title="Tomato leaf disease classifier", page_icon="🍅")


@st.cache_resource
def get_model():
    return load_model(DEFAULT_MODEL)


st.title("Tomato leaf disease classifier")
st.write("Upload a photo of a single tomato leaf on a plain background, or pick an example.")

upload = st.file_uploader("Leaf photo", type=["jpg", "jpeg", "png"])
choice = st.selectbox("Example", list(EXAMPLES), index=None, placeholder="Choose an example photo",
                      disabled=upload is not None)

source = upload or (EXAMPLES[choice] if choice else None)
if source:
    try:
        image = open_image(source)
    except Exception:
        st.error("This file could not be read as an image.")
        st.stop()
    image.thumbnail((800, 800))

    model = get_model()
    results = predict(model, image)
    name, probability = results[0]

    if probability < UNSURE_BELOW:
        st.warning(f"Not sure. The closest match is **{name}** ({probability:.0%}).")
    else:
        st.success(f"**{name}** ({probability:.0%})")

    left, right = st.columns(2)
    left.image(image, caption="Photo")
    right.image(overlay(image, grad_cam(model, image)), caption="Red areas influenced the answer most")

    st.subheader("Most likely classes")
    for label, value in results:
        st.progress(value, text=f"{label}: {value:.1%}")

st.caption("A learning project, not a diagnosis. The model knows ten tomato classes, was trained on lab photos, "
           "and gives one of those ten answers for any picture, even one that isn't a tomato leaf.")
