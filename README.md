# csci4521-final

Set up: 
 - make sure the repo is updated: `git pull`
 - create a virtual environment if not present: `python3 -m venv venv`
 - enter the virtual environment: `source venv/bin/activate`
 - install all dependencies: `pip install -r requirements.txt`

Set up (MSI):
 - On a login node...
     - make sure the repo is updated: `git pull`
     - create a virtual environment if not present: `module load conda` and `conda create -n py312 python=3.12 notebook jupyterlab -c conda-forge`
     - enter the virtual environment: `source activate py312`
     - install all dependencies: `pip install -r requirements.txt`
 - Create a Jupyter server...
     - I'm using the A40 gpu
     - Select CUDA 13.3.1
     - Add to the custom python environment box: `module load conda` and `source activate py312`

On the first run of main.py, the preprocess_data script should download the "NIH Chest X-rays" dataset from Kaggle (I found it easier just to upload the processed data to MSI though). This requires a kaggle API token, which the script will prompt you for. Go to [https://www.kaggle.com/settings/api](https://www.kaggle.com/settings/api) to set up your api token. If for any reason the data needs to be redownloaded, delete the raw_data folder.

Other Notes:
 - File upload limit to MSI is 10gb so we can't directly upload train_val_features.npy to MSI either; I used scp