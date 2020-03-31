
> [Link: 神经网络II Neural Networks II](http://www.ai-start.com/ml2014/html/week5.html)

```
9.1 代价函数
- 神经网络代价函数计算
- 理解: 术语

9.2 反向传播算法
- **`[Chapter 9(*)] 反向传播公式推导`**

9.3 反向传播算法的直观理解
- 一定要理解 **`[Chapter 9(*)] 反向传播公式推导`**
- 反向传播, 每个神经元, 权重, 代价函数关系, 如何从后往前一步步推导

9.4 实现注意：展开参数
- 代码实践课(略过)

9.5 梯度检验
- 代码实践课(略过)

9.6 随机初始化
- 代码实践课(略过)

9.7 综合起来
- **总结如何创建一个神经网络等**

9.8 自主驾驶
- 自动驾驶例子(略过)
```

***
# 9.1 代价函数
## 9.1.1 术语说明
- $m$ 个数据集
$(x^{(1)}, y^{(1)}), x^{(2)}, y^{(2)}), ... , x^{(m)}, y^{m)})$

- $L = 4$ 
layers 4层网络结构

- $s_l$ 第L层的 单元数量
**但不包含bias的值**

- $K$ 分类的数目
如果分2类, $K = 2$
如果分3类, $K = 3$

## 9.1.2 单分类或多分类

![image](http://www.ai-start.com/ml2014/images/8f7c28297fc9ed297f42942018441850.jpg)

(1) 左图: 只有两个分类
y = 0 or 1  不是0就是1的分类

可以参考这个例子:
![1](https://wx1.sinaimg.cn/mw1024/0074cDOyly1gc434elv51j31u90u07wh.jpg)

(2) 右图: 至少3个分类(多分类)
如果有2个分类的话, 直接用上面左图就可以了。

## 9.1.3 代价函数
cost funtion

### (9.1.3) 1. 回顾 逻辑回归 代价函数

**逻辑回归的代价函数 + 加入正则化**
**`这只是一层的代价函数`**
![1](https://wx2.sinaimg.cn/mw1024/0074cDOyly1gc30dd9wfej313y05sgml.jpg)

- $y^{(i)}$ 只一个输出, 输出又是标量(scalar)
- **但在神经元网络中, 是有多个输出的。并$h_\theta(x)$ 是一个$K$维度的向量**


### (9.1.3) 2. 神经网络 代价函数
![1](https://wx4.sinaimg.cn/mw1024/0074cDOyly1gc4bt9gqn5j317q060wfy.jpg)

#### (9.1.3) 2.1 基本代价函数 (前半公式说明)
**代价函数每个输出的值，都再加一起，是所有的代价函数总值**
![1](https://wx2.sinaimg.cn/mw1024/0074cDOyly1gc4bt9i88gj31qa0sytke.jpg)

```python
epsilon = 1e-5
loss = -Y * np.log(A + epsilon) - (1 - Y) * np.log(1 - A + epsilon)
# 代价函数和的平均值
J = (1 / m) * np.sum(loss)
```

#### (9.1.3) 2.2 术语提前说明
$\theta_{ji}^ {(l)}$
- 第$l$层的神经元 (一列)
- $\theta$ = weights = parameters 线
- $j$: 在l层的第$j$个
- $i$: 在l-1层的第$i$个

**`Terminology`**
**$l$: 第$l$层, $L$: 共几层**
- 共有$L = 4$层 输入层, 输出层, 隐藏层I, 隐藏层II
- $l$: $1 <= l <= 4$ 表明是第几个

**$k$: 最后分出类的个数**
- 有3类, cat, dog, bird
- $k = 3$

**$s_l$: 在第l层, 输出神经元的个数 `(但不包含bias的值)`**
**$S_L$: 在最后一层, 输出神经元的个数** $= k$的值

#### (9.1.3) 2.3 正则化 (后半公式说明)

单个神经元的正则化的优化公式
![1](https://wx2.sinaimg.cn/mw1024/0074cDOyly1gc4bt9hiu1j31dq0q2tdn.jpg)

![1](https://wx4.sinaimg.cn/mw1024/0074cDOyly1gc4bt9pst2j31js0rwgvv.jpg)

![1](https://wx4.sinaimg.cn/mw1024/0074cDOyly1gc4bt9gqn5j317q060wfy.jpg)
说明(举例):
$l = 1$ 第一层
$sl$ 层 第一层有4个神经元 (除了bias x0外)
$sl + 1$ 层 第二层有3个神经元 (除了bias x0外)

**`后边的一串正则化优化: 是将所有的线(theta), 但除了theta0的线, 相连接`**

***

# 9.2 反向传播算法
Backpropagation Algorithm
目标: $min_\theta J(\theta)$

## 9.2.1 向前传播(review)
![img](https://wx3.sinaimg.cn/mw690/0074cDOyly1gc5ajfqlq5j30p0156kgf.jpg)

## 9.2.2 反向传播算法
Backpropagation Algorithm

$\delta_j^{(l)} = a_j^{(4)}  - y_j$
- 在第 $l$ 层
- 第 $a_j$ 的误差值

反向传播算法目的: 计算的是某一层的参数对总体cost的影响.

```
每层的差值:
最后一层差值: error(4) = A - Y
倒数第二层: error(3) = np.dot(W(3).T, error(4)) * derivative(a(3))

np.dot(该层权重, 下一层差值) * 该层A
```

![image](https://wx1.sinaimg.cn/mw1024/701c57e5gy1gdcx6gfgzhj20zu0fy16x.jpg)

***

# 9.3 反向传播算法的直观理解
Backpropagation Intuition

## 9.3.1 正向传播
关系图
![1](https://wx1.sinaimg.cn/mw1024/0074cDOyly1gc5ca0kldcj315k0m6aqg.jpg)

$a_1^{(3)} = g(z_1^{(3)})$
$z_1^{(3)} = a_1^{(2)}w_1^{(2)} + a_2^{(2)}w_2^{(2)} + bias^{(2)})$

=> w相当于图上的$\theta$
![1](https://wx2.sinaimg.cn/mw1024/0074cDOyly1gc5ca0kxk2j315y0mee00.jpg)

## 9.3.2 代价函数近似为最初理解公式(`差的平方和`)
- 每个老师讲的都不是特别的一样
- 反向传播的代价函数, 可以直接忽略正则化部分
- $cost(i) =$一串log, 可以暂时忽略

**别想太复杂, 按照原来思路来也ok, 就是个近似!!!!!**
**cost function = (预测至 - 训练值) ^ 2**
![1](http://www.ai-start.com/ml2014/images/57aabbf26290e2082a00c5114ae1c5dc.png)

## 9.3.3 推导关系, 总结
![1](https://wx1.sinaimg.cn/mw1024/0074cDOyly1gc5ca0lhivj319e0pgx1y.jpg)

***

# 9.7 总结
Putting It Together

## 9.7.1 准备阶段
**`把出算法以外的框架都准备好`**

- pick up some architecture
选择网络结构是如何的? 需要有多少层, 每层多少个神经元?

- input layer: features
输入: 训练集的特征数$x^{(i)}$

- output layer: number of classes
结果: 分类

- hidden layer
**我们真正要决定的是隐藏层的层数和每个中间层的单元数**


## 9.7.2 训练模型
(1) randomly initialize weights

随机初始化权重

(2) implement forward propagation to get all **$a^{(i)}$**

利用正向传播方法计算所有的 **$a^{(i)}$**

(3) implement code to compute cost function **$J(\theta)$**

编写计算代价函数的代码

(4) implement back propogation to compute **derivatives** 

反向传播 求 所有的导数(weight的导数)

(5) use gradient checking to compare A(use back propagation) and B(numerical estimate of gradient)

检验偏导数是否满足条件

(6) 使用优化算法来最小化代价函数, 保证代价函数最小

**`神经网络的代价函数是 non-convex 非凸的`** 所以你训练的模型, **`一定是局部最小的`**, 反正就是让你用各种的方法来优化你的代价函数。

![image](https://wx1.sinaimg.cn/mw1024/701c57e5gy1gdcx5tkxyvj20y00u0q8a.jpg)
