import torch.nn as nn

class ConvNeuralNet(nn.Module):
    def __init__(self, num_classes=9):
        super(ConvNeuralNet, self).__init__()
        
        # Block 1
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True), 
            nn.Conv2d(in_channels=16, out_channels=16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2), 
            nn.Dropout(0.01)
        )
        
        # Block 2
        self.block2 = nn.Sequential(
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Dropout(0.01),
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  
            nn.Dropout(0.01)
        )
        
        # Block 3
        self.block3 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Dropout(0.01),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  
            nn.Dropout(0.01)
        )
        
        # Block 4
        self.block4 = nn.Sequential(
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2), 
            nn.Dropout(0.01)
        )
        
        # Compute the flattened feature size: 128 channels * 16 * 16 spatial size = 32768
        self.flatten_dim = 128 * 16 * 16
        
        # Fully connected layers
        self.fc = nn.Sequential(
            # Layer 1
            nn.Linear(self.flatten_dim, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.05),
            # Layer 2
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.05),
            # Layer 3
            nn.Linear(512, 256),  
            nn.ReLU(inplace=True),
            nn.Dropout(0.05),
            # Layer 4
            nn.Linear(256, 128), 
            nn.ReLU(inplace=True),
            nn.Dropout(0.05),
            # Layer 5
            nn.Linear(128, 64),  
            nn.ReLU(inplace=True),
            nn.Dropout(0.05),
            # Output Layer
            nn.Linear(64, num_classes)
        )
        
        
    def forward(self, x):
        x = self.block1(x)  
        x = self.block2(x)  
        x = self.block3(x)  
        x = self.block4(x) 
        x = x.view(x.size(0), -1)  # Flatten the tensor
        x = self.fc(x)
        return x  # Returns raw logits (use CrossEntropyLoss during training)
