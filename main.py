# ======= WHAT TO DO =========
# 1. Load and normalize the CIFAR10 training and test datasets using torchvision
# 2. Define a Convolutional Neural Network
# 3. Define a loss function
# 4. Train the network on the training data
# 5. Test the network on the test data

import torch
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

transform = transforms.Compose( # 여러 전처리를 순서대로 묶음
    [transforms.ToTensor(), # 이미지를 Pytorch 텐서로 바꾸고, 픽셀값을 보통 0~255에서 0~1로 스키일링 
     transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))] # 각 채널에 대해서 정규화를 거쳐 [1,1] 범위로 맞춤
)

# 학습 시에 한번에 4장 이미지를 묶어서 모델에 넣겠다
batch_size = 4

trainset = torchvision.datasets.CIFAR10(root='./data', train=True,
                                        download=True, transform=transform)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size,
                                          shuffle=True, num_workers=0)
testset = torchvision.datasets.CIFAR10(root='./data', train=False,
                                       download=True, transform=transform)
testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size,
                                         shuffle=False, num_workers=0)
classes = ('plane', 'car', 'bird', 'cat',
           'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

def imshow(img):
    img = img/2 +0.5  # 정규화 풀기
    npimg = img.numpy()
    plt.imshow(np.transpose(npimg, (1, 2, 0)))
    plt.show()

# Define a Convolutional Neural Network
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3,6,5)
        self.pool = nn.MaxPool2d(2,2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)
    
    def forward(self,x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1) # flatten all dimensions except batch
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

net = Net()

# Define Loss Function and optimizer
criterion = nn.CrossEntropyLoss() # 모델의 예측값과 정답 라벨 차이를 계산하는 loss 함수 정의
optimizer = optim.SGD(net.parameters(),lr=0.001,momentum=0.9) # 손실을 줄이도록 모델 가중치를 업데이트 하는 최적화 알고리즘

# Train the Network
for epoch in range(2):
    running_loss = 0.0
    for i, data in enumerate(trainloader, 0):
        inputs, labels = data

        # parameter gradient를 zero
        optimizer.zero_grad()

        # forward + backward + optimize
        outputs = net(inputs) # 신경망에서 얻은 결과
        loss = criterion(outputs,labels) # loss 함수에 넣어서 모델 예측 - 정답 라벨 
        loss.backward() # 역전파를 수행해서 각 파라미터의 gradient(기울기) 계산
        optimizer.step() # 실제 파라미터 값 변경

        # print statistics
        running_loss += loss.item()
        if i%2000 == 1999:
            print(f'[{epoch + 1}, {i + 1:5d}] loss: {running_loss / 2000:.3f}')
            running_loss = 0.0
print('Finished Training')

# 모델 저장
PATH = './cifar_net.pth'
torch.save(net.state_dict(), PATH)

dataiter = iter(testloader)
images, labels = next(dataiter)

# print images
imshow(torchvision.utils.make_grid(images))
print('GroundTruth: ', ' '.join(f'{classes[labels[j]]:5s}' for j in range(4)))

net = Net()
net.load_state_dict(torch.load(PATH, weights_only=True))
outputs = net(images)

_, predicted = torch.max(outputs, 1) # 첫번째 값은 안쓰겠다는 의미로 _에 버리고 두번째 값만 predicted에 받는다.
                                     # 1번 차원에서 최댓값을 찾은 것
print('Predicted: ', ' '.join(f'{classes[predicted[j]]:5s}'
                              for j in range(4)))

# 테스트 데이터로 정확도 확인
correct = 0
total = 0
with torch.no_grad():
    for data in testloader:
        images, labels = data
        # calculate outputs by running images through the network
        outputs = net(images)
        # the class with the highest energy is what we choose as prediction
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print(f'Accuracy of the network on the 10000 test images: {100 * correct // total} %')