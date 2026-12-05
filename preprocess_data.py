from pathlib import Path
import kagglehub

import pandas as pd
import torch
from torchcodec.decoders import decode_png
from torchvision.transforms import v2

from helpers import show_image_from_tensor

# Increment version after modifying this code so the data gets reprocessed
VERSION = 1
RAW_DATA_FOLDER = Path("./raw_data")
PROCESSED_DATA_FOLDER = Path("./processed_data")
CLASSES = ("No Finding", "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia", "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia")
N_CLASSES = len(CLASSES)
CLASSES_TO_LABEL = dict(zip(CLASSES, range(N_CLASSES)))

grayscaler = v2.Grayscale()
resizer = v2.Resize((256, 256))

def verify_raw_data_downloaded():
    if Path.is_dir(RAW_DATA_FOLDER):
        return # Data is already downloaded
    print("Raw data has not been downloaded yet. Enter your Kaggle api token to proceed (WARNING: this will download the entire 40gb dataset.)")
    kagglehub.login()
    kagglehub.dataset_download("nih-chest-xrays/data", output_dir=RAW_DATA_FOLDER)

def preprocess_data():
    # Check if this is necessary:
    if Path.is_dir(PROCESSED_DATA_FOLDER):
        with open(Path.joinpath(PROCESSED_DATA_FOLDER, "version.txt"), "r") as file:
            if int(file.read()) == VERSION:
                return # Data is processed and up-to-date

    print("Processing data")
    df = pd.read_csv(Path.joinpath(RAW_DATA_FOLDER, "Data_Entry_2017.csv"))

    # Read in each patient
    current_folder_number = 1 # NOTE: This is assuming images_002 has patient ids strictly greater than images_001, for example
    for _, image_name, labels in df[["Image Index", "Finding Labels"]].itertuples():
        # Find their image
        if not Path.is_file(Path.joinpath(RAW_DATA_FOLDER, f"images_{str(current_folder_number).zfill(3)}", "images", image_name)):
            print(f"Processed images_{str(current_folder_number).zfill(3)}")
            current_folder_number += 1
        image = decode_png(Path.joinpath(RAW_DATA_FOLDER, f"images_{str(current_folder_number).zfill(3)}", "images", image_name))
        
        # Process image
        image = resizer(grayscaler(image))

        # One (actually many) hot-encode label
        label = torch.zeros(N_CLASSES)
        for present_disease in labels.split("|"):
            if present_disease in CLASSES_TO_LABEL:
                label[CLASSES_TO_LABEL[present_disease]] = 1.0

        print(label)

    # Save as tensor file (?)

    # Update data version
    # with open(Path.joinpath(PROCESSED_DATA_FOLDER, "version.txt"), "w") as file:
    #     file.write(f"{VERSION}")