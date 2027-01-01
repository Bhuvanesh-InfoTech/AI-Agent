"""Streamlit app. Start with: streamlit run app.py"""
import tempfile

import streamlit as st

import agent

st.set_page_config(page_title="Chart, Critique, Repeat", layout="wide")
st.title("📊 Chart, Critique, Repeat")
st.caption("Upload a file, ask a question. The agent draws, reviews and improves the chart.")

uploaded = st.file_uploader("Upload a CSV or Excel file", type=["csv", "xlsx", "xls"])
if uploaded is None:
    st.stop()

try:
    df = agent.load_data(uploaded)
except Exception as e:
    st.error(f"Could not read the file: {e}")
    st.stop()

st.dataframe(df.head(10))
question = st.text_input("Your question", placeholder="Show monthly sales for each region")

if st.button("Create chart", type="primary"):
    if not question.strip():
        st.warning("Please type a question.")
        st.stop()
    try:
        with st.status("Agent working...") as status:
            out_dir = tempfile.mkdtemp(prefix="charts_")  # one folder per run
            st.session_state.result = agent.run_agent(df, question, out_dir, progress=st.write)
            st.session_state.asked = (uploaded.name, question)
            status.update(label="Done", state="complete")
    except Exception as e:
        st.session_state.pop("result", None)
        st.error(f"The agent could not finish: {type(e).__name__}: {e}")

result = st.session_state.get("result")
if result and st.session_state.get("asked") == (uploaded.name, question):
    v1, v2 = result["v1"], result["v2"]
    if not v1["ok"]:
        st.error("The chart code failed, even after 2 fixes. Try a more specific question.")
        st.code(v1["errors"][-1])
        st.stop()

    left, right = st.columns(2)
    with left:
        st.subheader("V1: first chart")
        st.image(v1["path"])
        with st.expander("Code"):
            st.code(v1["code"], language="python")
    with right:
        st.subheader("V2: improved chart")
        if v2["ok"]:
            st.image(v2["path"])
        else:
            st.warning("V2 code failed. V1 is kept.")
        with st.expander("Code"):
            st.code(v2["code"], language="python")

    st.info(f"**Better chart: {result['winner']}.** {result['reason']}")
    st.subheader("Reviewer feedback")
    st.text(result["feedback"])
    st.subheader("Insights")
    st.markdown(result["insights"].replace("$", "\\$"))
    with st.expander("Data profile"):
        st.text(result["profile"])
