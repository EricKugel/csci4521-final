# csci4521-final

Set up: 
 - make sure the repo is update: `git pull`
 - create a virtual environment if not present: `python3 -m venv venv`
 - enter the virtual environment: `source venv/bin/activate`
 - install all dependencies: `pip install -r requirements.txt`

On the first run of main.py, the preprocess_data script should download the "NIH Chest X-rays" dataset from Kaggle. This requires a kaggle API token, which the script will prompt you for. Go to [https://www.kaggle.com/settings/api](https://www.kaggle.com/settings/api) to set up your api token. If for any reason the data needs to be redownloaded, delete the raw_data folder.