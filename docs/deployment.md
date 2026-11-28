# Streamlit Community Cloud deployment

1. Push the public repository to GitHub.
2. Confirm `app.py`, `src/`, `requirements.txt` and GitHub Actions checks are present.
3. Open https://share.streamlit.io/ and sign in with GitHub.
4. Create an app using this repository, branch `main`, and main file `app.py`.
5. Select Python 3.11 or newer and deploy.

The dashboard generates the deterministic synthetic analysis on first startup if output artefacts are absent. The first run may take several minutes. No API secrets are required.

This is a portfolio demonstration, not an operational banking application. Never upload real transaction or cardholder data to the public app.
