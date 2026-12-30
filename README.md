# AI-Powered Resume Screening System

An educational Agentic AI application adapted from the author's LangGraph/Groq notebook. It evaluates job-related resume evidence with three parallel agents, then calculates a weighted score and routes to a review-support agent.

## Live demo

[Open the deployed Streamlit application](https://kurvashashanth-agentic-ai-resume-evaluator-app-v5s1yp.streamlit.app/)

## Application screenshots

### Overview and agent workflow

![Overview showing the three parallel agents and conditional workflow](screenshots/overview.jpg)

### Resume screening and file upload

![Resume screening form with job description input and PDF or TXT upload](screenshots/screening.jpg)

### Scoring methodology

![Weighted evaluation methodology and review thresholds](screenshots/methodology.jpg)

## Features
- PDF/TXT input, or synthetic sample candidates
- Skills (50%), experience/projects (30%), education (20%)
- Weighted score, conditional review workflow, evidence, gaps, suggested next steps
- Download evaluation CSV
- Streamlit web interface

## Local setup
Use Python 3.11 or 3.12. In the project directory:
```bash
python -m pip install -r requirements.txt
streamlit run app.py
```
Create `.streamlit/secrets.toml` locally (never commit it):
```toml
GROQ_API_KEY = "your-key"
```
Alternatively set the environment variable GROQ_API_KEY. Obtain your own key from https://console.groq.com/keys. The default model is openai/gpt-oss-120b, matching the notebook; you can set GROQ_MODEL to a compatible Groq model if needed.

## Deploy on Streamlit Community Cloud
1. Commit the contents of this folder to your GitHub repository (not its secrets file).
2. Go to https://share.streamlit.io/ and sign in.
3. Create an app from the repo, select the branch and main file path app.py (or its subfolder path).
4. In Advanced settings > Secrets add GROQ_API_KEY as TOML as above.
5. Deploy, then share the generated streamlit.app URL.

The hosted application does not require your local computer or Colab notebook to keep running. Hosting availability and provider quotas may vary.

## Architecture
Parse/redact → three parallel agents → weighted score → conditional review agent → display/export.
No user login, persistent database, training step, or stored model file is required. Credentials stay in server-side configuration. The application is a prototype, not an automated hiring decision system. Verify all outputs for accuracy and fairness. Do not upload real candidate data without authorization and consent. Redaction is incomplete, scanned PDFs are unsupported, and processing sends text to Groq. For production, add authentication, access controls, data handling policy and human oversight. No secret is included in the repository.

## Tests
```bash
python -m unittest discover -s tests
```

## Repository layout
```text
Agentic-AI-Resume-Evaluator/
├── app.py                  # Streamlit interface
├── screening.py            # LangGraph agents and scoring
├── requirements.txt        # Python dependencies
├── .streamlit/config.toml  # App theme and upload limit
├── .gitignore              # Excludes API secrets and generated files
├── screenshots/           # Screenshots of the deployed application
├── tests/test_screening.py # Unit and mocked workflow tests
└── README.md
```

The original notebooks and earlier source archive are retained in the repository for reference. The current application entry point is `app.py` at the repository root. The current workflow follows the updated notebook's 50/30/20 scoring weights and 75+/50+ review thresholds.

## Author
**Kurva Shashanth Kumar** — [GitHub](https://github.com/kurvashashanth)

Developed as an Agentic AI portfolio project using Python, LangGraph, Groq and Streamlit.
