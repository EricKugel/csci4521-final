import os
import kagglehub

RAW_DATA_FOLDER = "./raw_data"

def verify_raw_data_downloaded():
    if os.path.isdir(RAW_DATA_FOLDER):
        return # Data is already downloaded
    print("Raw data has not been downloaded yet. Enter your Kaggle api token to proceed (WARNING: this will download the entire 40gb dataset.)")
    kagglehub.login()
    kagglehub.dataset_download("nih-chest-xrays/data", output_dir=RAW_DATA_FOLDER)