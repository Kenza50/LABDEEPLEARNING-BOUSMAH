
import torchvision
import os

# Create the directory if it doesn't exist
if not os.path.exists('LAB 1/fashionDATA'):
    os.makedirs('LAB 1/fashionDATA')

# Download the FashionMNIST dataset
trainset = torchvision.datasets.FashionMNIST(root='LAB 1/fashionDATA', train=True, download=True)
testset = torchvision.datasets.FashionMNIST(root='LAB 1/fashionDATA', train=False, download=True)
