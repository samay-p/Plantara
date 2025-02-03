# imports
import os
import torch
import numpy as np
import random
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision import transforms
from Tomato_CNN import ConvNeuralNet # import cnn from other file

# reproducibility
def set_seed(seed):
    random.seed(seed) # random
    np.random.seed(seed) # numpy
    torch.manual_seed(seed) # pytorch cpu
    torch.cuda.manual_seed(seed) # pytorch gpu
    torch.cuda.manual_seed_all(seed) # pytorch all gpus

set_seed(11)

# checking for device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# transforms/preprocessing for data
my_transform = transforms.Compose([
    transforms.Resize((256, 256)), 
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.2),
    transforms.RandomAutocontrast(p=0.1),
    transforms.RandomRotation(degrees=35),
    transforms.ColorJitter(brightness=0.5),
    transforms.ToTensor()  
])

# data path
dataset_path = r'C:\Users\samay\VSCODE_Projects\JSSF25\PlantStress_Tomato\final_dataset_tomato'
dataset = ImageFolder(root=dataset_path, transform=my_transform)

# intiailizing and setting sample weights
class_weights = []
sample_weights = [0] * len(dataset)
for files in os.walk(dataset_path):
    if len(files) != 0:
        class_weights.append(1/len(files)) # higher weights for under-represented classes, and vice-versa

for idx, (data, label) in enumerate(dataset):
    class_weight = class_weights[label]
    sample_weights[idx] = class_weight

my_sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

# Stratified split of dataset into train, val, and test
# ratios: 75%, 12.5%, 12.5%
train_idx, temp_idx = train_test_split(range(len(dataset)), test_size=0.25, stratify=[label for _, label in dataset.imgs]) # _ is to ignore first element(path) only need label
val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, stratify=[dataset.imgs[i][1] for i in temp_idx]) # Further split the temp set into validation and test 

# Create subsets for train, validation, and test sets
train_dataset = Subset(dataset, train_idx)
val_dataset = Subset(dataset, val_idx)
test_dataset = Subset(dataset, test_idx)

# Create DataLoaders for each dataset with the sampler applied to the train set
train_loader = DataLoader(train_dataset, batch_size=32, sampler=my_sampler, num_workers=4)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=2)

# define model
model = ConvNeuralNet(num_classes=9).to(device) # where i left off... fix this and continue the rest
