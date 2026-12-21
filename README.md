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

On the first run of main.py, the preprocess_data script should download the "NIH Chest X-rays" dataset from Kaggle (I found it easier just to upload the processed data to MSI though). ~~This requires a kaggle API token, which the script will prompt you for. Go to [https://www.kaggle.com/settings/api](https://www.kaggle.com/settings/api) to set up your api token~~. It turns out the dataset must be public, and an api token is not always necessary, but it may still prompt you for a kaggle api key. If for any reason the data needs to be redownloaded, delete the raw_data folder. 

Other Notes:
 - Using the full image sizes with half precision floats results in 235gb of processed data. This doesn't fit in the MSI home folder or a default session scratch (although you can request a session with more scratch). Therefore I'm keeping the data in the shared class directory with a 3tb limit. I hope nobody minds.
 - I gave up on processing the data on my machine and uploading it to MSI after we switched to full image sizes.
 - I gave up on making the code easily portable between my computer and MSI; don't expect it to run on anything other than MSI. This may be an issue since the project submission seems to expect exactly one notebook which runs in Google Colab.
 - Remember that to accomodate the poster printing schedule, we must submit the poster by 12/16 at 5:00pm.
 - I have the weights for all the models trained stored in my MSI home directory, let me know if you need them. Also keep in mind that to use the stored weights, the class we send them to must be EXACTLY the same as it was when the model was trained. In an emergency we can probably just look at Github though.
 - File upload limit to MSI is 10gb so we can't directly upload processed files to MSI either; I used scp