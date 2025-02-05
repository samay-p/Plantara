# imports
import torch
import torch.nn as nn

# define Convolutional Neural Network
class ConvNeuralNet(nn.Module):
    # define layers
    def __init__(self, num_classes=9):
        super(ConvNeuralNet, self).__init__()
        
        # Layer Chunk 1
        self.Conv1 = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, stride=1)
        self.activ1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Layer Chunk 2
        self.Conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1)
        self.activ2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Layer Chunk 3
        self.Conv3 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1)
        self.activ3 = nn.ReLU()
        
        # Fully connected layers
        self.fc1 = nn.Linear(in_features= 64 * 60 * 60, out_features=128)
        self.fc2 = nn.Linear(in_features=128, out_features=64)
        self.fc3 = nn.Linear(in_features=64, out_features=num_classes)
    
    # define forward pass
    def forward(self, x):
        x = self.Conv1(x)
        x = self.activ1(x)
        x = self.pool1(x)
        
        x = self.Conv2(x)
        x = self.activ2(x)
        x = self.pool2(x)
        
        x = self.Conv3(x)
        x = self.activ3(x)
        
        # print(x.shape) # used in development to determine in_features to fc1
        x = x.view(x.size(0), -1) # used to manually flatten all dimensions except batch
        
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.fc3(x)
        
        return x # softmax not applied. Instead x returned as raw logits since cross entropy loss has internal softmax
