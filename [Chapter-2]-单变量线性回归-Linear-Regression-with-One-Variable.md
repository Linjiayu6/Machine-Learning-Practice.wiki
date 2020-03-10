```
>[第1周](http://www.ai-start.com/ml2014/html/week1.html#header-n0)

2.1 模型表示

2.2 代价函数

2.3 代价函数的直观理解I

2.4 代价函数的直观理解II

2.5 梯度下降

2.6 梯度下降的直观理解

2.7 梯度下降的线性回归

2.8 接下来的内容

2020.03.10 review
```

***

# 2.1 Model Representaion

![image](https://user-images.githubusercontent.com/13708045/73661886-d2fd1080-46d5-11ea-8fb2-bfaacee11846.png)
-> training set
-> algorithms
-> hypothesis (Model)

```python
建立模型model, 就需要考虑到, 模型是否有误差问题(modeling error), 误差小说明模型越好
```


***

# 2.2 Cost Function I

```python
We measure the "accuracy" of our hypothesis function by using a cost function
损失函数是用来评估: 模型预测值和真实值的误差, 损失越小, 模型越好。

square error function is commonly used for "regression" problems
平方误差函数 广泛应用在 回归的问题 
```

![image](https://user-images.githubusercontent.com/13708045/73661952-f4f69300-46d5-11ea-88f6-9ab1b477374e.png)


***


# 2.3 Cost Function II

### 2.3.1 例子说明
- 给定一组值 (1,1) (2,2) (3,3)
- h(x)函数为 h(x) = a + bx, a = 0
- h(x) = bx 求解的是b系数, 要保证代价函数值最小, b才是局部最优解
- 左边是给定b的值, 求解出当前模型的损失评估
- 右边是当前损失函数值的对应值
![image](https://user-images.githubusercontent.com/13708045/73661992-063f9f80-46d6-11ea-99d9-644b2d0a4f48.png)

### 2.3.2 gradient descent
**梯度下降找的是cost function的局部最优解**
![image](https://user-images.githubusercontent.com/13708045/73662212-5cacde00-46d6-11ea-99b8-1c119eb33556.png)

如图所示, 当b=1, J(b) = 0, 该点的拟合程度是最好的。


***
# 2.4 Cost Function III

![image](https://user-images.githubusercontent.com/13708045/73662084-2a9b7c00-46d6-11ea-8d0e-a18895e694e5.png)

***


# 2.5 Gradient Descent
梯度下降是一个用来求函数最小值的算法，我们将使用**梯度下降**算法来求出代价函数 的最小值。

### 2.5.1 例子
**(1) 如果你在某一处山顶上, 每次baby step下山, 从哪个方向走会尽快下山?**
![image](https://user-images.githubusercontent.com/13708045/74118932-724f6580-4bf8-11ea-8283-1f2e245ddef5.png)

**(2) 初始化, 如果换个方向呢? 结果会如何?**
你会发现, 两次结果是不同的, 当然是跟初始化的位置有关系


### 2.5.2 梯度下降算法
**描述：对赋值，使得按梯度下降最快方向进行，一直迭代下去，最终得到局部最小值。**

![image](https://wx4.sinaimg.cn/mw1024/0074cDOyly1gcp5k7b1soj31a20oehbk.jpg)

练习题, 第一次就做错了。
![image](https://wx2.sinaimg.cn/mw1024/0074cDOyly1gcp5k7c570j30vi0eumyq.jpg)
错选D, 其实是选B

***

# 2.6 Gradient descent

### 2.6.1 偏导数
- 图上这个红点的切线, 与函数相切在某一点
- 该直线的斜率(切点), 是该三角的高度/长度
- 如果是正斜率, 就是正导数, 相反是负导数
![image](https://user-images.githubusercontent.com/13708045/74118992-a6c32180-4bf8-11ea-93c7-998fb976b2c5.png)


### 2.6.2 $\alpha$ 学习率
learning rate
a 是步调 step, 不是斜率注意一下, 可以理解为学习速率.

小孩步子短虽然学习太慢 但铁杵磨成针; 大人步子大学习速率快, 但粗心大意。

##### $\alpha$ 存在问题
```
1. overfit
2. underfit
```
- 移动步调的问题
- $\alpha$太小: too slow
- $\alpha$太大: overshoot the minimun. fail to **`converge`**, 就是找不到最低点.

- 第二个图请注意, 如果初始化就是个局部最低点, 导数就是为0, 做什么都不会改变了。

![image](https://user-images.githubusercontent.com/13708045/74119008-b3e01080-4bf8-11ea-9dcf-6f5006d8fa51.png)

##### 优化解决
```python
逐步的减少 learning rate 的值
```
![image](https://user-images.githubusercontent.com/13708045/74119023-c1959600-4bf8-11ea-9794-e28ae60fd7ae.png)

***


# 2.7 Gradient descent for linear regression

### 2.7.1 模型、梯度下降
![imgs](http://wx4.sinaimg.cn/mw1024/701c57e5ly1gbzpg71fv9j20u00zx4qp.jpg)

- 对theta0, theta1 分别求导
- 带入到梯度下降公式中, 不断去找 theta0, theta1的局部最优解

![imgs](http://wx2.sinaimg.cn/mw1024/701c57e5ly1gbzpg6yfj7j20u00w7k2u.jpg)

### 2.7.2 非常重要的例子

一般俩说, 代价函数都是这种 
**`凸函数 convex function`**

线性来说, 图像就是个convex function, 像一个碗bow一样。

这种凸函数, 找到的值 都是全局最优解(没有局部最优).

![imgs](http://wx4.sinaimg.cn/mw1024/701c57e5ly1gbzpg6zlpij20oq19uha8.jpg)

### 2.7.3 Batch gradient descent
- 我们看的是整体, 处理是着眼于整体, 整批的训练样本

```python
1. Batch gradient descent 批量梯度下降
2. Stochastic gradient descent 随机梯度下降
3. Mini-batch gradient descent 小批量梯度下降
```