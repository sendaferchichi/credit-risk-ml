import joblib
import streamlit as st

from src.data import load_config
from src.decision import decide, threshold_from_ratio
from src.explain import top_reasons


@st.cache_resource
def load_everything():
    return load_config(), joblib.load("models/model.pkl"), joblib.load("data/examples.pkl")


config, model, data = load_everything()
X, outcome = data["X"], data["outcome"]
ratio = config["decision"]["cost_ratio"]

st.title("Credit risk: loan decision with reasons")
st.caption("Demo on real clients from the validation set (Home Credit data).")

choice = st.selectbox("Pick an example client", range(len(X)),
                      format_func=lambda i: f"Client {i + 1}")
row = X.iloc[[choice]]

p = float(model.predict_proba(row)[:, 1][0])
refuse = bool(decide(p, ratio))

st.metric("Default probability", f"{p:.1%}")
st.caption(f"Refusal threshold: {threshold_from_ratio(ratio):.1%} "
           f"(a default costs {ratio}x more than a refused good client)")
if refuse:
    st.error("Decision: REFUSE")
else:
    st.success("Decision: APPROVE")

st.subheader("Top reasons")
reasons = top_reasons(model, row)
st.bar_chart(reasons)
st.caption("Positive = pushes toward default, negative = toward approval. "
           "The strongest reasons are often third-party scores (EXT_SOURCE), "
           "which are opaque: a known limit of this model.")

st.write("What really happened: " + ("defaulted" if outcome.iloc[choice] == 1 else "repaid"))