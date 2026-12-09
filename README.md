StudyLM AI — Streamlit starter
A NotebookLM-inspired learning notebook built with Streamlit and the OpenAI API.
Included in this starter
- Upload PDF, DOCX, TXT and Markdown sources
- Extract source text (PDF page numbers are retained)
- Chunk and embed source text for semantic search
- Ask questions grounded in uploaded sources
- Inline source labels and source list in answers
- Generate summaries, flashcards, quizzes, study guides, mind-map outlines,
  slide-deck outlines and audio-overview scripts
- Session notes and downloads
This is a practical starter/MVP, not a complete feature-for-feature NotebookLM clone.
It currently generates an audio script, not an audio file; it creates text outlines
for mind maps and slides, not rendered diagrams or PPTX files. User accounts,
persistent cloud storage, sharing, website ingestion, YouTube ingestion, OCR for
scanned PDFs, and production-grade access controls are not included yet.
1. Run locally
Use Python 3.10 or newer.
python -m venv .venv
Activate the environment:

Windows
.venv\Scripts\activate
macOS/Linux
source .venv/bin/activate
Install dependencies:
pip install -r requirements.txt
2. Add your OpenAI API key
Create .streamlit/secrets.toml and add:
OPENAI_API_KEY = "your_openai_api_key_here"
Or, for a local test session, paste the key into the password field in the app sidebar.

Never commit secrets.toml or expose your API key in screenshots, source code,
or a public GitHub repository. API usage may incur charges; check your account's
API billing and limits.
3. Start the app
streamlit run app.py
4. Deploy to Streamlit Community Cloud
1. Push app.py, requirements.txt, and README.md to a GitHub repository.
2. Do not push .streamlit/secrets.toml.
3. In Streamlit Community Cloud, create an app from that repository.
4. Open the app's settings/secrets area and add:
OPENAI_API_KEY = "your_openai_api_key_here"
5. Deploy, then test with a small text PDF first.
Supported files and limitations
- PDF: text-based PDFs. Scanned/image-only PDFs require OCR and are not readable in this version.
- DOCX: paragraph text is extracted. Complex tables, images, and embedded objects may not be fully extracted.
- TXT/MD: UTF-8 text.
- Large documents can consume API tokens and embedding costs. Start with a few smaller documents.
- The app stores processed documents and notes in Streamlit session state. They are not durable;
  refreshing the session or restarting the app can clear them. Add persistent storage before
  using it as a multi-user production service.
- Embedding and chat model names can be changed in the sidebar if your API account supports them.
Troubleshooting
401 Incorrect API key
- Confirm the key is an OpenAI API key, not a key from another provider.
- Check that there are no extra spaces or quotation marks inside the value.
- Confirm the key is active and belongs to the intended OpenAI project.
- Update the Streamlit app Secrets and reboot/redeploy the app.
- If a key was exposed publicly, revoke it and create a new one.
Model not found / access denied
The selected model may not be available to your API project. Change the model field in
the sidebar to a model your project can access.
No readable text found
The PDF may be scanned. Run OCR first or use a text-based PDF.
Project structure
studylm-ai/
├── app.py
├── requirements.txt
├── README.md
└── .streamlit/
    └── secrets.toml   # local only; do not commit
