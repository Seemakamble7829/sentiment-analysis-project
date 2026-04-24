# Deep Learning Based Sentiment Analysis Web Application

This repository is a complete final-year project implementing sentiment analysis on the IMDb dataset. It includes both a classical ML model (TF-IDF + Logistic Regression) and a Deep Learning model (Embedding + Bi-LSTM). A Streamlit web app is provided to interact with the trained models.

## Project structure

- `train.py` - end-to-end training script (preprocessing, training, evaluation, saving artifacts)
- `preprocess.py` - reusable preprocessing utilities used by training and the Streamlit app
- `app.py` - Streamlit web application for inference
- `IMDB Dataset.csv` or `dataset.csv` - dataset (place the Kaggle file here)
- `models/` - saved models and tokenizer/vectorizer
- `outputs/` - generated plots and wordclouds after training
- `requirements.txt` - Python dependencies
- `README.md` - this file


## Quick start (local)

1. Create a virtual environment and activate it (Windows PowerShell example):

```powershell
python -m venv venv; .\venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Place the IMDb dataset CSV in the project root. The script will look for `IMDB Dataset.csv` or `dataset.csv`.

4. Train models and generate artifacts:

```powershell
python train.py
```

This will create `models/` and `outputs/` directories with saved models and visualizations.

5. Run the Streamlit app:

```powershell
streamlit run app.py
```


## Deployment

To publish the app:

1. Push the repository to GitHub (create a new repo and push the project files). Include `IMDB Dataset.csv` only if allowed—otherwise exclude it and load dataset separately.

2. Deploy on Streamlit Community Cloud:
   - Sign in to https://share.streamlit.io
   - Connect your GitHub repo and select `app.py` as the entrypoint.


## Notes for evaluation and extension

- The training script is intentionally simple and readable for a final-year project. You can extend it with hyperparameter tuning, model ensembling, and experiments comparing LSTM vs GRU or transformer-based approaches.
- For production, consider adding model versioning, CI, unit tests, and containerization (Docker).

## Contact

If you need help running this project or extending it for your thesis, open an issue or contact your project supervisor.
