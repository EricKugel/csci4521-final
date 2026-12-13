import shutil
import tqdm
from pathlib import Path
import kagglehub

import pandas as pd
import numpy as np
import torch

from torch.utils.data import Dataset, DataLoader, Subset
from torchcodec.decoders import decode_png
from torchvision.transforms import v2

from helpers import show_image_from_tensor

# Increment version number after modifying this code so the data gets reprocessed
VERSION = 5
MSI_MODE = False

RAW_DATA_FOLDER = Path("/projects/standard/csci4521/shared/kugel018/raw_data")
MSI_DATA_FOLDER = Path("/projects/standard/csci4521/shared/kugel018/processed_data")
PROCESSED_DATA_FOLDER = Path("/projects/standard/csci4521/shared/kugel018/processed_data")
CLASSES = ("No Finding", "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia", "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia") # Order taken from the paper
N_CLASSES = len(CLASSES)
CLASSES_TO_LABEL = dict(zip(CLASSES, range(N_CLASSES)))

RESIZED_IMAGE_SIZE = 1024 # Assumes we always want square images
BATCH_SIZE = 2048
TRAIN_VAL_SPLIT = 0.1

"""
Downloads the raw data from Kaggle, if it is not already downloaded. Requires a
Kaggle API token (visit https://www.kaggle.com/settings/api).

This is skipped if processed data is found, meaning we can upload the processed
data directly to MSI and skip the raw data downloading and processing
"""
def download_data():
    global RAW_DATA_FOLDER
    if Path.is_dir(RAW_DATA_FOLDER):
        return # Data is already downloaded

    if Path.is_dir(Path("/tmp/data/raw_data")):
        RAW_DATA_FOLDER = Path("/tmp/data/raw_data")
        return

    if Path.is_dir(PROCESSED_DATA_FOLDER):
        if Path.exists(Path.joinpath(PROCESSED_DATA_FOLDER, "version.txt")):
            with open(Path.joinpath(PROCESSED_DATA_FOLDER, "version.txt"), "r") as file:
                if int(file.read()) == VERSION:
                    print("Processed data found - skipping raw data download")
                    return

    print("Raw data has not been downloaded yet. Enter your Kaggle api token to proceed (WARNING: this will download the entire 40gb dataset.)")
    kagglehub.login()
    kagglehub.dataset_download("nih-chest-xrays/data", output_dir=RAW_DATA_FOLDER)

"""
Preprocesses the raw data in raw_data, stores the results in processed_data.

First checks if the data has already been processed. This is the case when the processed_data
folder exists, and its version number in processed_data/version.txt matches the version number
at the top of this file. If the version number in processed_data/version.txt matches, it is
guaranteed that this function made it through all data and successfully processed it all. Otherwise,
any half-complete or out-of-date data is deleted.

All samples are read in from the main csv file and split into test and train/val based on the provided
text files from the raw data (I assume ensures the same patient doesn't appear in both test and train/val,
for example.) 

Image pipeline:
 - image filename is found from the csv file (but this doesn't say which folder it's in)
 - try the current folder, if it's not in there, assume this folder is exhausted, try the next folder.
   this assumption seems to be okay since all images in train_val_list.txt and test_list.txt are found
 - read the png image in gray color mode (returns a tensor of size (1, 1024, 1024) of type uint8)
 - resize the image (returns a tensor of size (1, 256, 256) of type uint8)
 - change type to float16 (returns a tensor of size (1, 256, 256) of type float16, values between 0.0-255.0)
 - scale between 0 and 1 (returns a tensor of size (1, 256, 256) of type float16, values between 0.0-1.0)

Labels: Converts the list of present diseases to a tensor of size (15) of type float16, where there is a 1 
at position i if disease CLASSES[i] is present. This means there may be more than one 1 in this vector (multi-target!).
I also decided that "No Finding" should have its own class instead of simply being an absence of other classes,
so if a scan has no findings, its label is (1.0, 0.0, 0.0, ...).

Auxiliary data is also stored with minimal processing. It probably won't end up being needed.

Stores the results as memory mapped npy files. I think they should be fairly efficient to use once we create a Dataset and Dataloader.

This takes about 15 minutes to complete on my computer, and with version 1 processing the result is ~15 gb.
"""
def preprocess_data():
    global MSI_MODE
    if Path.is_dir(MSI_DATA_FOLDER):
        if Path.exists(Path.joinpath(MSI_DATA_FOLDER, "version.txt")):
            with open(Path.joinpath(MSI_DATA_FOLDER, "version.txt"), "r") as file:
                if int(file.read()) == VERSION:
                    MSI_MODE = True
                    return # Data is processed and up-to-date
        shutil.rmtree(MSI_DATA_FOLDER)
    
    # Check if this is necessary:
    if Path.is_dir(PROCESSED_DATA_FOLDER):
        if Path.exists(Path.joinpath(PROCESSED_DATA_FOLDER, "version.txt")):
            with open(Path.joinpath(PROCESSED_DATA_FOLDER, "version.txt"), "r") as file:
                if int(file.read()) == VERSION:
                    return # Data is processed and up-to-date
        shutil.rmtree(PROCESSED_DATA_FOLDER)
    PROCESSED_DATA_FOLDER.mkdir()

    print("Processing data")

    df = pd.read_csv(Path.joinpath(RAW_DATA_FOLDER, "Data_Entry_2017.csv"))
    # There's an extra comma at the end of the header row, creating an 11th column of nans
    df = df.dropna(axis=1, how="all") 

    with open(Path.joinpath(RAW_DATA_FOLDER, "train_val_list.txt"), "r") as file:
        TRAIN_VAL_IMAGES = set(file.read().strip().split())
    with open(Path.joinpath(RAW_DATA_FOLDER, "test_list.txt"), "r") as file:
        TEST_IMAGES = set(file.read().strip().split())
    N_TRAIN_VAL = len(TRAIN_VAL_IMAGES)
    N_TEST = len(TEST_IMAGES)

    # NOTE: No grayscaler since decode_png is currently reading in gray mode
    process_image = v2.Compose([
        v2.Resize(RESIZED_IMAGE_SIZE),
        v2.ToDtype(torch.float16, scale=True) # Scales between 0.0 and 1.0
    ])

    # Create memmapped data files
    data_files = {}
    for dataset_split in ["train_val", "test"]:
        n = N_TRAIN_VAL if dataset_split == "train_val" else N_TEST
        shape_types = {
            "features": (n, 1, RESIZED_IMAGE_SIZE, RESIZED_IMAGE_SIZE),
            "labels": (n, N_CLASSES),
            "auxiliary": (n, 9)
        }
        for dataset_type in ["features", "labels", "auxiliary"]:
            data_files[f"{dataset_split}_{dataset_type}"] = np.lib.format.open_memmap(
                Path.joinpath(PROCESSED_DATA_FOLDER, f"{dataset_split}_{dataset_type}.npy"),
                mode = "w+",
                # Storing strings, floats, etc all together as 8 bytes each...
                # Might be a pain later sorry
                dtype = "U8" if dataset_type == "auxiliary" else "float16",
                shape = shape_types[dataset_type]
            )
    train_val_i = 0
    test_i = 0
    
    # Read in each image
    current_folder_number = 1 # NOTE: This is assuming images_002 has patient ids strictly greater than images_001, for example
    for i, image_name, labels_string, *auxiliary  in tqdm.tqdm(df.itertuples(), total=N_TRAIN_VAL + N_TEST):
        if i % 1024 == 0:
            for data_file in data_files.values(): # Unsure if this is necessary.
                data_file.flush()
            
        # Find their image
        if not Path.is_file(Path.joinpath(RAW_DATA_FOLDER, f"images_{str(current_folder_number).zfill(3)}", "images", image_name)):
            # Have to squeeze past MSI data limits
            # shutil.rmtree(Path.joinpath(RAW_DATA_FOLDER, f"images_{str(current_folder_number).zfill(3)}"))
            current_folder_number += 1 # Try the next folder!
        # NOTE: Specifying mode="GRAY" instead of "RGB" is a 2x speedup but I'm not entirely clear what it does. Maybe we should make sure it is okay to use
        image = decode_png(Path.joinpath(RAW_DATA_FOLDER, f"images_{str(current_folder_number).zfill(3)}", "images", image_name), mode="GRAY")
        
        # Process image
        image = process_image(image)

        # One (actually many) hot-encode label
        label = torch.zeros(N_CLASSES, dtype=torch.float16)
        for present_class in labels_string.split("|"):
            if present_class in CLASSES_TO_LABEL:
                label[CLASSES_TO_LABEL[present_class]] = 1.0

        # Append to data files
        if image_name in TRAIN_VAL_IMAGES:
            data_files["train_val_features"][train_val_i] = image.numpy()
            data_files["train_val_labels"][train_val_i] = label.numpy()
            data_files["train_val_auxiliary"][train_val_i] = np.array(auxiliary)
            train_val_i += 1
        elif image_name in TEST_IMAGES:
            data_files["test_features"][test_i] = image[0].numpy()
            data_files["test_labels"][test_i] = label.numpy()
            data_files["test_auxiliary"][test_i] = np.array(auxiliary)
            test_i += 1
        else:
            print("ERROR: Image from main csv file not in either train/val or test list")
            quit()

    # On version 1 this did not print. Looks like we found all images
    if train_val_i != N_TRAIN_VAL:
        print(f"WARNING: {train_val_i} train/validate images found, expected {N_TRAIN_VAL}")
    if test_i != N_TEST:
        print(f"WARNING: {test_i} test images found, expected {N_TEST}")

    # Flush
    for data_file in data_files.values():
        data_file.flush()

    # Update data version
    with open(Path.joinpath(PROCESSED_DATA_FOLDER, "version.txt"), "w") as file:
        file.write(f"{VERSION}")

class CustomDataset(Dataset):
    def __init__(self, features_file, labels_file):
        self.features = torch.from_numpy(np.lib.format.open_memmap(features_file))
        self.labels = torch.from_numpy(np.load(labels_file))
        self.n = len(self.features)
    def __len__(self):
        return self.n
    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

def get_dataloaders(batch_size = BATCH_SIZE): 
    train_val_dataset = CustomDataset(Path.joinpath(PROCESSED_DATA_FOLDER, "train_val_features.npy"), Path.joinpath(PROCESSED_DATA_FOLDER, "train_val_labels.npy"))
    test_dataset = CustomDataset(Path.joinpath(PROCESSED_DATA_FOLDER, "test_features.npy"), Path.joinpath(PROCESSED_DATA_FOLDER, "test_labels.npy"))

    # I think there should be minimal patient overlap from train to val since
    # patients appear to be contiguous, however this wouldn't fly for the train/test split
    val_start = int(len(train_val_dataset) * (1 - TRAIN_VAL_SPLIT))
    # Needs to be Subset, for whatever reason slice notation doesn't work
    train_dataset = Subset(train_val_dataset, range(val_start))
    val_dataset = Subset(train_val_dataset, range(val_start, len(train_val_dataset)))

    train_dataloader = DataLoader(train_dataset, batch_size = batch_size, shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size = batch_size)
    test_dataloader = DataLoader(test_dataset, batch_size = batch_size)

    return train_dataloader, val_dataloader, test_dataloader

def MSI_load_data(batch_size = BATCH_SIZE):
    # # Even with 48gb of RAM, an A40 can't train a CNN on all 14gb 256x256 at once since for example a layer with four kernels
    # # quadruples the amount of VRAM used. Still need batchloaders :(
    # train_val_X = torch.from_numpy(np.lib.format.open_memmap(Path.joinpath(MSI_DATA_FOLDER, "train_val_features.npy"))).to("cuda")
    # train_val_y = torch.from_numpy(np.lib.format.open_memmap(Path.joinpath(MSI_DATA_FOLDER, "train_val_labels.npy"))).to("cuda")
    # test_X = torch.from_numpy(np.lib.format.open_memmap(Path.joinpath(MSI_DATA_FOLDER, "test_features.npy"))).to("cuda")
    # test_y = torch.from_numpy(np.lib.format.open_memmap(Path.joinpath(MSI_DATA_FOLDER, "test_labels.npy"))).to("cuda")
    # val_start = int(train_val_X.shape[0] * (1 - TRAIN_VAL_SPLIT))
    # return ((train_val_X[:val_start], train_val_y[:val_start]),), ((train_val_X[:val_start], train_val_y[:val_start]),), ((test_X, test_y),)
    pass
    
download_data()
preprocess_data()