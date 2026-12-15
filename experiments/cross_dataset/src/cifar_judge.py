"""CIFAR-10 ResNet-56 from chenyaofo/pytorch-cifar-models."""
import torch
from torch import nn
from torchvision.models.resnet import BasicBlock



def stage(cin, cout):
    projection = None
    stride = 1 if cin == cout else 2
    if stride == 2:
        projection = nn.Sequential(nn.Conv2d(cin, cout, 1, stride=2, bias=False), nn.BatchNorm2d(cout))
    return nn.Sequential(BasicBlock(cin, cout, stride, projection),
                         *(BasicBlock(cout, cout) for _ in range(8)))


class CifarJudge(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.layer1 = stage(16, 16)
        self.layer2 = stage(16, 32)
        self.layer3 = stage(32, 64)
        self.fc = nn.Linear(64, 10)
        # chenyaofo/image-classification-codebase, conf/cifar10.conf
        self.register_buffer("mean", torch.tensor([0.4914, 0.4822, 0.4465])[:, None, None], persistent=False)
        self.register_buffer("std", torch.tensor([0.2023, 0.1994, 0.2010])[:, None, None], persistent=False)

    def forward(self, x):
        x = ((x + 1) * 0.5 - self.mean) / self.std
        x = self.bn1(self.conv1(x)).relu()
        x = self.layer3(self.layer2(self.layer1(x)))
        return self.fc(x.mean((2, 3)))
