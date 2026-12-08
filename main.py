import load_data
from helpers import *
from v1_simple_cnn import CNN

import torch.nn as nn

# Training parameters
num_epochs = 10
print_interval = 1
learning_rate = 0.01
batch_size = 512
num_kernels = 8
image_w, image_h = load_data.RESIZED_IMAGE_SIZE, load_data.RESIZED_IMAGE_SIZE
n_classes = load_data.N_CLASSES

# Create model
network = CNN(image_w, image_h, num_kernels, n_classes)

# Get dataloaders from disk
train_X, train_y, val_X, val_y, test_X, test_y = load_data.get_dataloaders(batch_size)
train, val, test = train_

# I tried Adam but I think it overflowed the float16s because everything turned into nans
optimizer = torch.optim.SGD(network.parameters(), lr=learning_rate)
# For multi-label classification, use binary cross-entropy loss
# https://stackoverflow.com/questions/59336899/which-loss-function-and-metrics-to-use-for-multi-label-classification-with-very
loss_function = nn.BCEWithLogitsLoss()

trainAndGraph(network, train, val, loss_function, optimizer, num_epochs, learning_rate, print_interval)

computeLabelAccuracy(network, train, "Train Set")
computeLabelAccuracy(network, val, "Val Set")