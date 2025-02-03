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
        
        # Dropout for regularization
        self.dropout1 = nn.Dropout(0.3)
        
        # Layer Chunk 4
        self.Conv4 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, stride=1)
        self.activ4 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Layer Chunk 5
        self.Conv5 = nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, stride=1)
        self.activ5 = nn.ReLU()
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Layer Chunk 6
        self.Conv6 = nn.Conv2d(in_channels=256, out_channels=512, kernel_size=2, stride=1)
        self.activ6 = nn.ReLU()
        self.pool5 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Flatten before sending to fully connected layers
        self.flatten = nn.Flatten()
        
        # Fully connected layers
        self.fc1 = nn.Linear(in_features= 512 * 8 * 8, out_features=256)
        self.activ7 = nn.ReLU()
        self.dropout2 = nn.Dropout(0.15)
        self.fc2 = nn.Linear(in_features=256, out_features=128)
        self.fc3 = nn.Linear(in_features=128, out_features=64)
        self.fc4 = nn.Linear(in_features=64, out_features=32)
        self.fc5 = nn.Linear(in_features=32, out_features=num_classes)
    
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
        
        x = self.dropout1(x)
        
        x = self.Conv4(x)
        x = self.activ4(x)
        x = self.pool3(x)
        
        x = self.Conv5(x)
        x = self.activ5(x)
        x = self.pool4(x)
        
        x = self.Conv6(x)
        x = self.activ6(x)
        x = self.pool5(x)
        
        x = self.flatten(x)
        
        x = self.fc1(x)
        x = self.activ7(x)
        x = self.dropout2(x)
        x = self.fc2(x)
        x = self.fc3(x)
        x = self.fc4(x)
        x = self.fc5(x)
        
        return x # softmax not applied. Instead x returned as raw logits since cross entropy loss has internal softmax
