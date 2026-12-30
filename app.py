import csv
import io
import os

import streamlit as st
from screening import MODEL, SAMPLE_JD, SAMPLES, WEIGHTS, build_graph, extract_text, make_requester

st.set_page_config(page_title="Resume Screening Studio", page_icon="📋", layout="wide")
st.sidebar.title("Resume Screening Studio")
page = st.sidebar.radio("Navigation", ["Overview", "Screen resumes", "Methodology"])
st.sidebar.divider()
st.sidebar.caption("LangGraph · Groq · Streamlit")
st.sidebar.caption("Educational prototype. Human review is required.")

def get_key():
    try:
        return st.secrets.get("GROQ_API_KEY", "") or os.getenv("GROQ_API_KEY", "")
    except Exception:
        return os.getenv("GROQ_API_KEY", "")

if page == "Overview":
    st.title("AI-Powered Resume Screening")
    st.write("Evaluate resume evidence against a job description using three parallel agents.")
    a,b,c = st.columns(3)
    a.metric("Specialist agents", 3)
    b.metric("Evaluation dimensions", 3)
    c.metric("Conditional paths", 3)
    st.subheader("How it works")
    st.graphviz_chart('''digraph {
        rankdir=LR; node [shape=box, style=rounded];
        Parse -> Skills; Parse -> Experience; Parse -> Education;
        Skills -> Score; Experience -> Score; Education -> Score;
        Score -> "Shortlist review"; Score -> "Human review"; Score -> "Gap review";
    }''')
    st.info("Open Screen resumes in the sidebar to evaluate PDFs or TXT files, or try the synthetic sample candidates.")
    st.caption("Model recommendations support a reviewer; they do not make final hiring decisions.")
elif page == "Methodology":
    st.title("Methodology")
    for k,w in WEIGHTS.items():
        st.write(f"**{k.title()} — {w:.0%}**")
        st.progress(w)
    st.markdown("**Score ranges:** 75–100: shortlist for review; 50–74: human review; 0–49: match gaps to review.")
    st.write("The score is a weighted aggregation of LLM assessments, not a validated probability of job performance. Scores may be wrong or biased. Verify evidence independently and do not use this tool for automatic rejection.")
    st.write("Text extraction supports PDF and TXT; scanned PDFs require OCR. The parser attempts to remove contact information and certain personal fields, but cannot guarantee anonymization. Input text is limited to 6,000 resume and 3,000 job description characters.")
    st.write("On evaluation, redacted text is sent to Groq for inference. Avoid submitting sensitive or real candidate data without permission. The app does not explicitly write resumes or results to disk; the external provider and hosting platform have their own data policies.")
else:
    st.title("Screen resumes")
    st.caption("Compare job-related evidence; verify all results with a human reviewer.")
    key = get_key()
    if not key:
        st.info("Add GROQ_API_KEY in the Streamlit app's Secrets settings, or configure it locally.")
    jd = st.text_area("Job description", value=SAMPLE_JD, height=155, max_chars=3000)
    mode = st.radio("Resume source", ["Synthetic samples", "Upload resumes"], horizontal=True)
    files = []
    if mode == "Upload resumes":
        files = st.file_uploader("PDF or TXT files (up to 10 files, 10 MB each)", type=["pdf","txt"], accept_multiple_files=True)
    consent = st.checkbox("I understand resume and job text will be sent to Groq, and I will use only data I am authorized to process.")
    run = st.button("Run evaluation", type="primary", disabled=not (key and consent and jd.strip() and (mode=="Synthetic samples" or files)))
    if run:
        st.session_state.pop("screen_results", None)
        rows, errors = [], []
        if len(files) > 10:
            st.error("Please upload at most 10 files.")
        else:
            graph = build_graph(make_requester(key, os.getenv("GROQ_MODEL", MODEL)))
            inputs = SAMPLES if mode == "Synthetic samples" else [(f.name, f.getvalue()) for f in files]
            bar = st.progress(0, text="Starting evaluation")
            for i,(name,data) in enumerate(inputs,1):
                try:
                    resume = data if mode == "Synthetic samples" else extract_text(name,data)
                    result = graph.invoke({"jd":jd,"resume":resume}, {"max_concurrency":3})
                    rows.append({"candidate":f"Candidate {i}" if mode!="Synthetic samples" else name, **{k:result[k] for k in ["score","decision","advice",*WEIGHTS]}})
                except Exception as exc:
                    errors.append(f"Candidate {i}: evaluation failed ({type(exc).__name__}). Verify file readability, credentials and provider availability.")
                bar.progress(i/len(inputs),text=f"Processed {i} of {len(inputs)}")
            rows.sort(key=lambda x:x["score"],reverse=True)
            st.session_state["screen_results"] = (rows,errors)
            bar.empty()
    if "screen_results" in st.session_state:
        rows, errors = st.session_state["screen_results"]
        st.subheader("Latest evaluation results")
        st.caption("Results reflect the last completed run, not unsaved changes to the inputs.")
        for message in errors:
            st.warning(message)
        if rows:
            a,b,c=st.columns(3)
            a.metric("Evaluated",len(rows))
            b.metric("Average match score",f"{sum(r['score'] for r in rows)/len(rows):.1f}/100")
            c.metric("Refer for shortlist review",sum(r["decision"]=="Shortlist for review" for r in rows))
            st.dataframe([{"Candidate": r["candidate"], "Score":r["score"],"Suggested review":r["decision"]} for r in rows],hide_index=True,use_container_width=True)
            for r in rows:
                with st.expander(f"{r['candidate']} · {r['score']}/100 · {r['decision']}",expanded=len(rows)==1):
                    cols=st.columns(3)
                    for col,k in zip(cols,WEIGHTS):
                        d=r[k]
                        with col:
                            st.metric(k.title(),f"{d['score']:.0f}/100")
                            st.progress(d["score"]/100)
                            st.text(d["evidence"])
                            for gap in d["gaps"]:
                                st.text("• "+gap)
                    st.markdown("**Suggested next steps for the reviewer**")
                    for item in r["advice"]:
                        st.text("• "+item)
            buffer=io.StringIO()
            writer=csv.writer(buffer)
            writer.writerow(["candidate","score","suggested_review","skills","experience","education"])
            for r in rows:
                writer.writerow([r["candidate"],r["score"],r["decision"],*[r[k]["score"] for k in WEIGHTS]])
            st.download_button("Download evaluation CSV",buffer.getvalue(),"resume_evaluation.csv","text/csv")
        if st.button("Clear results"):
            st.session_state.pop("screen_results",None)
            st.rerun()
