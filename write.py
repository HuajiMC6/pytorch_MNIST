import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import MNIST
import matplotlib.pyplot as plt
import tkinter as tk
from PIL import Image, ImageDraw

# 定义一个Net类， 是神经网络的主题
class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        # 包含4个全连接层
        # 输入为28*28的图像
        # 中间三层放了64个节点
        self.fc1 = torch.nn.Linear(28*28, 64)
        self.fc2 = torch.nn.Linear(64, 64)
        self.fc3 = torch.nn.Linear(64, 64)
        # 输出为10个数字类别
        self.fc4 = torch.nn.Linear(64, 10)

    # 定义了前向传播过程
    # x是图像输入
    # 每层传播中
    #     先做全连接线性计算： self.fc*
    #     再套上一个激活函数： torch.nn.functional.relu
    def forward(self, x):
        x = torch.nn.functional.relu(self.fc1(x))
        x = torch.nn.functional.relu(self.fc2(x))
        x = torch.nn.functional.relu(self.fc3(x))
        # 输出层通过softmax归一化：
        #      log_softmax是为了提高计算的稳定性，在log_softmax之外，又套上了一个对数运算
        x = torch.nn.functional.log_softmax(self.fc4(x), dim=1)
        return x

# 导入数据
def get_data_loader(is_train):
    # 首先定义数据转换类型：ToTensor
    #      Tensor就是一个多维数组， 中文叫张量，是常见概念
    to_tensor = transforms.Compose([transforms.ToTensor()])

    # 下载MNIST数据集
    # 第一个参数是下载目录
    # is_train： 导入训练集还是测试集
    data_set = MNIST("", is_train, transform=to_tensor, download=True)
    # batch_size=15： 一个批次包含15张图片
    # shuffle=True：表示数据是随机打乱的
    # 最后，返回数据加载器
    return DataLoader(data_set, batch_size=15, shuffle=True)

# 评估神经网络的识别正确率
def evaluate(test_data, net):
    n_correct = 0
    n_total = 0
    with torch.no_grad():
        # 从测试集中按批次去除数据
        # 计算神经网络的预测值， 与结果进行比较， 累加正确预测的数量
        # argmax函数计算一个税额中最大值的序号， 也就是预测的手写结果
        for (x, y) in test_data:
            outputs = net.forward(x.view(-1, 28*28))
            for i, output in enumerate(outputs):
                if torch.argmax(output) == y[i]:
                    n_correct += 1
                n_total += 1
    # 返回正确率
    return n_correct / n_total

def main():
    # 导入训练集和测试集
    train_data = get_data_loader(is_train=True)
    test_data = get_data_loader(is_train=False)

    # 初始化神经网络
    net = Net()

    # 打印初始网络的正确率
    print("initial accuracy:", evaluate(test_data, net))
    # 训练神经网络， 是pytorch的固定写法
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
    # epoch：有时需要在一个数据集上反复训练神经网络几个轮次，可以提高数据集的利用率
    # 每个轮次就是一个epoch
    for epoch in range(5):
        for (x, y) in train_data:
            # 初始化
            net.zero_grad()
            # 正向传播
            output = net.forward(x.view(-1, 28*28))
            # 计算插值
            #     nll_loss： 是一个对数损失函数， 是为了匹配前面log_softmax的对数运算
            loss = torch.nn.functional.nll_loss(output, y)
            # 反向误差传播
            loss.backward()
            # 优化网络参数
            optimizer.step()
        print("epoch", epoch, "accuracy:", evaluate(test_data, net))

    # 创建一个Tkinter窗口
    root = tk.Tk()
    root.title("手写数字识别")

    # 创建一个28x28的画布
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
        # 调整图像大小为28x28，使用Image.LANCZOS替代Image.ANTIALIAS
        resized_image = image.resize((28, 28), Image.LANCZOS)
        # 将图像转换为Tensor
        to_tensor = transforms.ToTensor()
        tensor_image = to_tensor(resized_image).view(-1, 28*28)
        # 进行预测
        with torch.no_grad():
            output = net.forward(tensor_image)
            predict = torch.argmax(output)
        # 显示预测结果
        result_label.config(text=f"预测结果: {int(predict)}")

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

if __name__ == "__main__":
    main()
