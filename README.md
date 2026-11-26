# AxleGuard Demo

Public demo app for axle surface crack screening. At startup, the service fits a logistic regression model from the included sampled grayscale training features. It does not include the original image collection or notebook.

## Run
`pip install -r requirements.txt` then `python app.py`; open http://localhost:8765.

The included train/test feature arrays and held-out example images are a small subset used by this demo. Model results are for demonstration and are not a safety inspection.
