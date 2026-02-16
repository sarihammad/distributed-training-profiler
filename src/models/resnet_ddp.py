"""
ResNet Model for Distributed Training Testing

A simplified ResNet implementation for benchmarking and comparison
with transformer-based models.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    """Basic ResNet block with two 3x3 convolutions."""
    
    expansion = 1
    
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, 
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # Shortcut connection
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                         stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x):
        identity = x
        
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        
        out += self.shortcut(identity)
        out = F.relu(out)
        
        return out


class ResNetDDP(nn.Module):
    """
    ResNet model optimized for distributed training profiling.
    
    This is a simplified ResNet that's small enough to profile easily
    but large enough to show realistic distributed training patterns.
    """
    
    def __init__(self, num_classes=1000, layers=[2, 2, 2, 2]):
        """
        Args:
            num_classes: Number of output classes
            layers: Number of blocks in each stage (e.g., [2,2,2,2] for ResNet-18)
        """
        super().__init__()
        
        self.in_channels = 64
        
        # Initial convolution
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # ResNet stages
        self.layer1 = self._make_layer(64, layers[0], stride=1)
        self.layer2 = self._make_layer(128, layers[1], stride=2)
        self.layer3 = self._make_layer(256, layers[2], stride=2)
        self.layer4 = self._make_layer(512, layers[3], stride=2)
        
        # Global average pooling and classifier
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)
        
        self._init_weights()
    
    def _make_layer(self, out_channels, num_blocks, stride):
        """Create a ResNet stage with multiple blocks."""
        layers = []
        
        # First block may have stride > 1 for downsampling
        layers.append(BasicBlock(self.in_channels, out_channels, stride))
        self.in_channels = out_channels
        
        # Remaining blocks
        for _ in range(1, num_blocks):
            layers.append(BasicBlock(out_channels, out_channels, stride=1))
        
        return nn.Sequential(*layers)
    
    def _init_weights(self):
        """Initialize weights using Kaiming initialization."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Input tensor [batch_size, 3, 224, 224]
        
        Returns:
            logits: [batch_size, num_classes]
        """
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        
        return x
    
    def count_parameters(self):
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_resnet_config(variant='resnet18'):
    """
    Create ResNet configurations.
    
    Args:
        variant: 'resnet18', 'resnet34', 'resnet50', etc.
    
    Returns:
        Configuration dictionary
    """
    configs = {
        'resnet18': {
            'layers': [2, 2, 2, 2],
            'num_classes': 1000,
        },
        'resnet34': {
            'layers': [3, 4, 6, 3],
            'num_classes': 1000,
        },
        'resnet50': {
            'layers': [3, 4, 6, 3],
            'num_classes': 1000,
            # Would use Bottleneck blocks instead of BasicBlock
        },
    }
    
    return configs.get(variant, configs['resnet18'])


if __name__ == "__main__":
    # Test model creation
    print("Testing ResNetDDP model...")
    
    model = ResNetDDP(num_classes=1000, layers=[2, 2, 2, 2])
    print(f"Model parameters: {model.count_parameters():,}")
    
    # Test forward pass
    batch_size = 4
    x = torch.randn(batch_size, 3, 224, 224)
    
    with torch.no_grad():
        output = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print("Test passed!")
