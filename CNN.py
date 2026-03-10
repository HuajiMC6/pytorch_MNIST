import os

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import tkinter as tk
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
import numpy as np

# use GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

# 定义数据预处理
transform = transforms.Compose([
    transforms.ToTensor(),  # 将图像转换为张量
    transforms.Normalize((0.1307,), (0.3081,))  # 归一化处理
])

# 加载训练集和测试集，返回数据加载器
trainset = torchvision.datasets.MNIST(root='', train=True,
                                      download=False, transform=transform)
trainloader = DataLoader(trainset, batch_size=64, shuffle=True)

testset = torchvision.datasets.MNIST(root='', train=False,
                                     download=False, transform=transform)

testloader = DataLoader(testset, batch_size=64, shuffle=False)

# 定义卷积神经网络模型
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 3 * 3, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = self.pool(torch.relu(self.conv3(x)))
        x = torch.relu(self.conv4(x))
        x = x.view(-1, 64 * 3 * 3)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# 初始化模型、损失函数和优化器
model = SimpleCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.5)

# 训练模型
def train_model(model, trainloader, criterion, optimizer, epochs):
    losses = []
    losses_detail = []

    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        loss_record = 0.0
        for i, data in enumerate(trainloader, 0):
            inputs, labels = data
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            loss_record += loss.item()
            if i % 200 == 199:
                print(f'[{epoch + 1}, {i + 1:5d}] loss: {running_loss / 200:.3f}')
                losses_detail.append(running_loss / 200)
                running_loss = 0.0
        losses.append(loss_record / len(trainloader))

    plt.rcParams['font.sans-serif'] = ['SimHei']  # 解决中文显示问题
    plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

    # 绘制折线图
    plt.plot(range(1, epochs + 1), losses, label='训练Loss', marker='o', linestyle='-')
    plt.plot(np.arange(0.25, 5.1, 0.25), losses_detail, label='训练Loss（详细）', marker='s', linestyle='--')

    # 添加图表元素
    plt.title('MNIST模型训练/测试Loss变化')
    plt.xlabel('训练轮数（Epoch）')
    plt.ylabel('损失值（Loss）')
    plt.legend()  # 显示图例
    plt.grid(True, alpha=0.3)  # 显示网格
    plt.tight_layout()  # 调整布局

    # 显示图片
    plt.show()

# 测试模型
def test_model(model, testloader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data in testloader:
            images, labels = data
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    print(f'Accuracy of the network on the 10000 test images: {100 * correct / total}%')

weight_path = "mnist_cnn_weights.pth"

if os.path.exists(weight_path):
    model.load_state_dict(torch.load(weight_path))
    print(f"权重已从{weight_path}加载")
else:
    # 训练和测试模型
    train_model(model, trainloader, criterion, optimizer, epochs=5)
    test_model(model, testloader)

    # 核心：保存模型的state_dict（权重字典）
    torch.save(model.state_dict(), weight_path)
    print(f"模型权重已保存到：{weight_path}")

# 创建一个Tkinter窗口
root = tk.Tk()
root.title("手写数字识别")

# 创建一个28x28的画布（实际显示为280x280以方便手写）
canvas_width = 280
canvas_height = 280
canvas = tk.Canvas(root, width=canvas_width, height=canvas_height, bg="white")
canvas.pack()

# 绘制表格
for i in range(1, 28):
    canvas.create_line(i * 10, 0, i * 10, canvas_height, fill="gray")
    canvas.create_line(0, i * 10, canvas_width, i * 10, fill="gray")

# 创建一个PIL图像用于保存手写数据
image = Image.new("L", (280, 280), 0)
draw = ImageDraw.Draw(image)

# 鼠标拖动事件处理函数
def paint(event):
    x1, y1 = (event.x - 5), (event.y - 5)
    x2, y2 = (event.x + 5), (event.y + 5)
    canvas.create_oval(x1, y1, x2, y2, fill="black", width=10)
    draw.ellipse([x1, y1, x2, y2], fill=255, width=10)

canvas.bind("<B1-Motion>", paint)

# 识别按钮点击事件处理函数
def recognize():
    # 调整图像大小为28x28
    resized_image = image.resize((28, 28), Image.LANCZOS)
    # 应用与训练数据相同的预处理
    input_tensor = transform(resized_image).unsqueeze(0).to(device)
    # 进行预测
    model.eval()
    with torch.no_grad():
        output = model(input_tensor)
        _, predicted = torch.max(output.data, 1)
    # 显示预测结果
    result_label.config(text=f"预测结果: {predicted.item()}")

# 清除按钮点击事件处理函数
def clear():
    canvas.delete("all")
    draw.rectangle([0, 0, 280, 280], fill=0)
    result_label.config(text="预测结果: ")
    # 重新绘制表格
    for i in range(1, 28):
        canvas.create_line(i * 10, 0, i * 10, canvas_height, fill="gray")
        canvas.create_line(0, i * 10, canvas_width, i * 10, fill="gray")

# 创建识别按钮
recognize_button = tk.Button(root, text="识别", command=recognize)
recognize_button.pack()

# 创建清除按钮
clear_button = tk.Button(root, text="清除", command=clear)
clear_button.pack()

# 创建显示预测结果的标签
result_label = tk.Label(root, text="预测结果: ")
result_label.pack()

root.mainloop()
