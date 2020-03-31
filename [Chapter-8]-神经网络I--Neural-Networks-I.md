>[Link: 神经网络](http://www.ai-start.com/ml2014/html/week4.html)

```
8.1 非线性假设
- 为什么解释为什么用神经网络?
- 特征值太多, 无论线性或者逻辑回归, 都不能很好的有效处理, 所以我们需要神经网络.

8.2 神经元和大脑
- 简单介绍, 神经网络为了让机器模拟大脑🧠用的

8.3 模型表示1
- terminology:
  - activiation激活值
  - bias 偏置
  - weights 权重 = $\theta$ parameters
  - $x$ 特征值

- layer: 
  - 输入层
  - 输出层
  - 隐藏层 (hidden layer)


8.4 模型表示2
- 结构关系是什么?
- 如何从上一层传递数据至下一层
- 结构公式自己要写出来


8.5 特征和直观理解I
- 理解, 思考, 很重要


8.6 样本和直观理解II
- 理解, 思考, 很重要
- 通过这样的方式, 一层层的创建, 最终形成神经网络


8.7 多类分类
- 单一分类的扩展
```

***

# 8.1 非线性假设
Non-linear Hypotheses

```
特征值太多, 无论线性或者逻辑回归, 都不能很好的有效处理, 所以我们需要神经网络.
```

**[计算负荷]**
无论是**线性回归还是逻辑回归**, 都有个问题是: 当$x$ **特征值 features太多**, **计算**有很大的**负荷**。

**[例子]**
检测图片是否是车? 
计算机看到的肯定是像素点亮度和颜色的矩阵。
- 如果我们使用逻辑回归来判断是否是车车的话。某点像素点使用分类法，且像素为50 * 50, 就有2500个像素点, 有2500个特征。
- 如果我们将两两特征组合构成一个多项式, 就会有 2500 * 2500/2 = 3百万个特征
两两特征组合 例如$x1x2+x2x3+x3x4^2$
![1](https://wx3.sinaimg.cn/mw690/0074cDOyly1gc3sqei1n1j315w0ocang.jpg)


***

# 8.2 神经元和大脑
Neurons and the Brain

> 神经网络当初已经过时, 但是当初是为了可以mimic the machine of brain模拟大脑机器。
> 随着计算机计算能力的提升, 它可以处理大量数据的特点, 又让其火起来了。

**Neural Networks: 
Algorithms that try to mimic the brain**

***

# 8.3 模型表示I
Model Representation

## 8.3.1 生物上的神经元

- 神经元有输入层, 输出层
- 输入层: 接受其他神经元的信息
- 输出层: 以电脉冲的形式发给其他神经元

![image](https://wx3.sinaimg.cn/mw690/0074cDOyly1gc3u6pq9l9j310e0jeakp.jpg)


## 8.3.2 logistic regression 类逻辑回归模型
可以看做是单一神经网络
![image](https://wx3.sinaimg.cn/mw690/0074cDOyly1gc3u6ppxdmj30zo0fwwl6.jpg)

我们通常说这个是
- $h_\theta(x)$ :  **`激励函数`**  **sigmoid(logistic) activation function**
- sigmoid 只针对非线性
- sigmoid function: $1 / 1 + e^{-z}$
- $\theta$ **`在神经元中叫做 weights(=parameters) 权重`**


## 8.3.3 完整例子
(1) 层
- input layer
- output layer
- hidden layer(s) 存在多层

(2) 术语
- a: activation 激活层
- bias 偏置 = 对应 $\theta_0$的计算
- $x_1, x_2, ..., x_n$是特征值 features
- 每个神经元连接的线, 理解为是$\theta$

![image](https://wx3.sinaimg.cn/mw690/0074cDOyly1gc3u6prox2j30u00z6neu.jpg)


## 8.3.4 向前传播 Forward propagation
- 每个a 都是上一层所有x 和 每个对应的weights 权重决定的。
- 这种从左到右的算法叫做FORWARD PROPAGATION

## 8.3.5 矩阵表示
```math
X =
\begin{bmatrix}
x_0 \\
x_1 \\
x_2 \\
x_3
\end{bmatrix}
```

```math
\theta =
\begin{bmatrix}
   \theta_{10}&\theta_{11}&\theta_{12}&\theta_{13} \\
 ... & ... & ... & ... \\
 \theta_{30}&\theta_{31}&\theta_{32} &\theta_{33}\\
\end{bmatrix}
```

```math
a =
\begin{bmatrix}
a_1 \\
a_2 \\
a_3
\end{bmatrix}
```


```math
\theta X = a
```

```
如果规定: 一列为一组数据的话
A = np.dot(theta.T, X)
```
![image](https://wx3.sinaimg.cn/mw690/0074cDOyly1gc3vmbc8y4j31400u0x6r.jpg)

***


# 8.4 模型表示II
Model Representation
![image](https://wx3.sinaimg.cn/mw690/0074cDOyly1gc3vnxzhdyj30vv0u0gvd.jpg)

## 8.4.1 上图公式的手写版
- 图上可以先单看某个$a_1^{(2)}$项

![1](https://wx1.sinaimg.cn/mw690/0074cDOyly1gc41h8q9jij30u00x94qq.jpg)

- 把左侧都挡上, 其实像极了个逻辑回归

![1](https://wx2.sinaimg.cn/mw690/0074cDOyly1gc41h8kt48j31a20u04qq.jpg)

## 8.4.2 总结
- 你要知道一些术语都是什么? activation(= $x$), bias, weights(=$\theta$)
- layers: input, output, hidden layers
- 从正向传播中, 如何从上一层传递内容至下一层的

**$a_0, a_1, ...$ 是 $x_0, x_1, ...$的`进化体`**
例如:
- **从$x_0$ 进化成 从$a_1$ 进化成 从$a_2$**
- **`所以进化后的特征值, 远比更高次幂的x要厉害`**
- 这就是为什么优于逻辑回归 和 线性回归

***

# 8.5 特征和直观理解 I
Examples and Intuitions I 
**`非常好的例子, 一定要仔细看`**

## 8.5.1 构建 x1 AND x2
![1](https://wx3.sinaimg.cn/mw1024/0074cDOyly1gc434eluohj30u70u04qp.jpg)

## 8.5.2 构建 x1 OR x2
与 ## 8.5.1 构建 x1 AND x2不同的是, weights  $\theta_0$权重是不同。

![1](https://wx1.sinaimg.cn/mw1024/0074cDOyly1gc434elv51j31u90u07wh.jpg)
这两个例子可以看出来: **`weights权重取值不同, 相应该函数的表示也不同`**

***

# 8.6 特征和直观理解 II
Examples and Intuitions II

构建神经网络
**一定要理解 # 8.5 特征和直观理解 I的例子**
![1](https://wx1.sinaimg.cn/mw1024/0074cDOyly1gc43ozj5t4j30ua0u0qv5.jpg)


***
# 8.7 多类分类
Multiclass Classification

- 如何使用神经网络 做 多类别分类
- 是个单一分类的扩展
- **`如何找到合适的 weights权重值`(= $\theta$ = parameters参数) + `bias是关键`**

![1](https://wx1.sinaimg.cn/mw1024/0074cDOyly1gc43x78iuzj30tu0j6k1a.jpg)

![image](https://d3c33hcgiwev3.cloudfront.net/imageAssetProxy.v1/VBxpV7GvEeamBAoLccicqA_3e7f67888330b131426ecffd27936f61_Screenshot-2016-11-23-10.59.19.png?expiry=1585785600000&hmac=9IqxekUSw8OOtrUctlVpd9ZW18PNA9dm0nEvaDW22BI)
