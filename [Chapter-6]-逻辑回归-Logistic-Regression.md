[逻辑回归(Logistic Regression) 学习课件](http://www.ai-start.com/ml2014/html/week3.html)

```
6.1 分类问题
- classification
- logistic regression 逻辑回归
- 逻辑回归: 通过对其进行概率分类, 分别进入y=0或y=1

6.2 逻辑回归介绍
- **`sigmoid function`**
= logistic regression model 逻辑回归

6.3 判定边界
- 模型的分界线叫做判定边界 或 决策边界

6.4 代价函数
- 逻辑回归的代价函数为什么不能用线性回归的代价函数? (convex)
- 逻辑回归的代价函数是什么样子的? 为什么要这样?

6.5 简化的成本函数和梯度下降
- 逻辑回归的 **`cost function`**
- 逻辑回归的 **`梯度下降算法`**

6.6 高级优化
- 梯度下降算法的优化

6.7 多类别分类：一对多
- 多元分类问题
```

***
逻辑回归模型
![image](https://wx3.sinaimg.cn/large/0074cDOyly1gclezvzi3rj30u0140qv6.jpg)

推导公式
![image](https://wx3.sinaimg.cn/large/0074cDOyly1gclezvtbwaj30u01404qr.jpg)

规范化
![image](https://wx4.sinaimg.cn/large/0074cDOyly1gclezvnimfj31400u0kjm.jpg)

![规范化](https://wx2.sinaimg.cn/large/0074cDOyly1gcnptrs1lxj32h10u01gk.jpg)
***
# 6.1 分类问题
classification: logistic regression

>binary classification problem

**(1) 分类**
例子: 
- email: spam or not?
- tumor: 恶性 or 良性?

$y\in\{0,1\}$
- 0: negative class
- 1: positive class

**(2) 多类分类问题**
called: multi-class classification problem $y\in\{0,1,2,3\}$

**(3) 例子**
如果我们用linear regression 线性回归
上图: 看起来没啥大问题
- 一条线, 因为是线性回归
- 大于0.5是预测为1, 小于0.5预测为0

下图: 很有问题
- 一个不是很相关的数据, 加入, 完全跑偏了整个模型
- **`分类 不能 使用线性回归?`**
![img](https://wx2.sinaimg.cn/mw1024/701c57e5ly1gc1znmu43dj20os0xkdr7.jpg)

- **`classification 用 logistic regression 逻辑回归`**

***

# 6.2 逻辑回归介绍
假说表示
Hypothesis Representation

### 6.2.1 Logistic Regression Model
模型: $0 < h_\theta(x) < 1$

### 6.2.2 Sigmoid function
sigmoid function 和 logistic function 是一回事儿

(1) 原函数 $z = \theta^T x$
(2) sigmoid function(值从0到1) $g(z) = 1 / 1 + e^-$$^z$ return **probability**

![image](https://wx4.sinaimg.cn/mw1024/701c57e5ly1gc1znmu0osj216e0my48r.jpg)

**说明: 原函数z, 值大于等于0, 说明是y=1 positive; 否则, y=0 negative**

抛开$g(z) = 1 / 1 + e^-$$^z$, 只看 $z$ => $z = \theta^T x$

**$z >= 0$ : $y(z) = 1$**
**$z < 0$  :  $y(z) = 0$**

因为: $g(z) = h_\theta(x)$
**$h_\theta(x) >= 0.5$  :  $y(z) = 1$**
**$h_\theta(x) < 0.5$  :   $y(z) = 0$**


### 6.2.3 概率 `Probability`
$h\theta(x) = P(y=1 | x;\theta)$
在给定x的条件下, y = 1的概率
probability that y = 1, given x, parameterized by $\theta$

给定$\theta$ 对某个特征为$x$的病人, y=0的概率( 或 y=1的概率)

`重要!`
$P(y=1 | x;\theta)$ + $P(y=0 | x;\theta) = 1$


***

# 6.3 决策边界
Decision Boundary

(1) $h_\theta(x) = g(\theta_0 + \theta1x_1 + \theta2x_2) = \theta^T X$
(2) $g(z)$ is sigmoid function
$y = 1 / 1 + e^{-z} = 1 / 1 + e^{-\theta^T X}$

![image](http://www.ai-start.com/ml2014/images/1073efb17b0d053b4f9218d4393246cc.jpg)

![image](http://www.ai-start.com/ml2014/images/f71fb6102e1ceb616314499a027336dc.jpg)
这条线就是模型的分界线, 所以这条线叫做 **`Decision Boundary`**

因为该条线将数据分成两个部分, y=0的部分 和 y=1的部分

***


# 6.4 逻辑回归模型
Cost Function

### 6.4.1 模型
![1](https://wx2.sinaimg.cn/mw1024/701c57e5ly1gc1znmsd1yj20oy0k8q7x.jpg)


### 6.4.2 不能用 线性回归方法 求 逻辑回归 的损失函数

- 因为linear function 是线性的, 它的损失函数, 肯定会有一个最低点的 或者是局部的最低(因为是 **convex 凸函数**)
- 但是如果要 逻辑函数, 按照线性方式计算cost function的话, 图像会像右侧最下面一样(**non-convex**) 这样会找不到最小值的
- 总结就是: **`因为不是凸函数 convex`** 按照线性回归方法的话, 收敛或找最小值会找不到

**`所以我们不能用线性回归的cost function, 去代表逻辑回归`**
![1](https://wx2.sinaimg.cn/mw1024/701c57e5ly1gc1znn2dtxj21pf0u0e81.jpg)

### 6.4.3 逻辑回归 Cost Function

![1](https://wx4.sinaimg.cn/mw1024/701c57e5ly1gc210xr5wrj20pu18ee81.jpg)

**`这样设计的好处是:`**
$z = h_\theta(x)$
$g(z) = 1 / 1 + e^-$$^z$
![image](http://www.ai-start.com/ml2014/images/1073efb17b0d053b4f9218d4393246cc.jpg)

- $z > 0$, $g(z) > 0.5$ 说明$z$越大, 是$y=1$的类别几率越大。$z = 1$, 也说明该代价函数的导数$derivative=0$。
**`也就是说: 从0-1, z逐渐大, 斜率越小, 是该分类的几率越大`**

- $z < 0$, $g(z) < 0.5$ 说明z越小, 是$y = 0$类别几率越大。 $z = 0$, 代价函数导数$derivative=0$
**`也就是说: 从0-1, z逐渐小, 斜率越小, 是该分类的几率越大`**

![image](http://www.ai-start.com/ml2014/images/ffa56adcc217800d71afdc3e0df88378.jpg)

***





# 6.5 简化的成本函数和梯度下降
Simplified Cost Function and Gradient Descent

### 6.5.1 cost function 和 gradient descent 公式
![image](http://www.ai-start.com/ml2014/images/eb69baa91c2fc6e7dd8ebdf6c79a6a6f.png)

**完全等价于上面的两个if**

##### `cost function 简化公式`
```math
Cost(h_\theta(x), y)=
-y\log(h_\theta(x)) - (1-y)\log(1-h_\theta(x))
```
- if y = 带入
- if y = 0 带入 
- 和图上的表示是一样的

##### `gradient descent 公式`

```math
J(\theta) = 1/m \displaystyle\sum_{i=1}^n Cost(h_\theta(x^{(i)}), y^{(i)}))
```
Cost 公式带入

```math
J(\theta) = -1/m \displaystyle\sum_{i=1}^n y^{(i)}\log(h_\theta(x^{(i)})) + (1-y^{(i)})\log(1-h_\theta(x^{(i)}))
```
这个公式是从 统计学 极大似然法得来的

### 6.5.2 求导数(求$J\theta$最小)

- $min(J(\theta))$ -> GET $\theta$
- given new x
- output:
```math
h_\theta(x) = 1 / 1 + e^{-\theta^Tx}
```
- **`cost function`**
```math
J(\theta) = 1/m \displaystyle\sum_{i=1}^n Cost(h_\theta(x^{(i)}), y^{(i)}))
```
```math
J(\theta) = -1/m \displaystyle\sum_{i=1}^n y^{(i)}\log(h_\theta(x^{(i)})) + (1-y^{(i)})\log(1-h_\theta(x^{(i)}))
```

- **`gradient descent`**

**`我们需要更新所有的`$\theta$**
```math
\theta =
\begin{bmatrix}
   \theta_0 \\
   \theta_1 \\
   ... \\
   \theta_n
\end{bmatrix}
```
**iterate 不断迭代**$\theta$
```math
\theta_j = \theta_j - \alpha(
\frac{dJ(\theta)}{d_{\theta_j}})
```
导数为:
```math
\frac{dJ(\theta)}{d_{\theta_j}} = 1 / m \displaystyle\sum_{i=1}^n (h_\theta(x^{(i)}) - y^{(i)})) x^{(i)}_j
```

最终梯度下降公式为: **`iterate 不断迭代`**$\theta$ 
**for循环, 同时更新所有的**$\theta$
```math
\theta_j = \theta_j - \alpha( 1 / m \displaystyle\sum_{i=1}^n (h_\theta(x^{(i)}) - y^{(i)})) x^{(i)}_j)
```

**`这个公式和线性回归的梯度下降一样`**

答案是他们不一样的 $h_\theta(x)$

**线性回归:**
```math
h_\theta(x) = \theta^TX = \theta_0x_0 + \theta_1x_1 + ... + \theta_nx_n
```

**逻辑回归:** **因为在$\theta^TX$ 基础上包了一层sigmoid function**
```math
h_\theta(x) = \frac{1}{1 + e^{-\theta^TX}}
```

**`下降梯度规则相同, 但是假设函数不一样`**

##### 有点问题
![images](https://camo.githubusercontent.com/28c4f5158f84d0b22aeeabe2dee80ae4291ada49/68747470733a2f2f7778332e73696e61696d672e636e2f6d77313032342f3030373463444f796c79316763657372706f7773796a333075303135746232392e6a7067)

##### 这个推导ok
![images](https://wx4.sinaimg.cn/mw1024/0074cDOyly1gcfynkliqej30u0140hdv.jpg)

![images](https://wx3.sinaimg.cn/mw1024/0074cDOyly1gcfynk6s5wj30x90u0kel.jpg)


***


# 6.6 高级优化
Advanced Optimization
上一节课
- 逻辑回归的review/recap
- $h\theta(x)$
- $J(\theta)$ (Cost function)
- $\theta_j$ 迭代求梯度下降

![1](http://www.ai-start.com/ml2014/images/394a1d763425c4ecf12f8f98a392067f.png)

- 梯度下降: 反复执行 迭代优化 $\theta_j$
- 如果我们想知道$\theta$ 的最小值, 关键是要得出 **`导数`** 的值。
- 还有一些算法更复杂更高效，例如共轭梯度法 BFGS (变尺度法) 和L-BFGS (限制变尺度法)。本质上都是求导数, 更快收敛converge得出 $\theta_j$

总而言之: 你只要知道了该 代价函数对$\theta_j$的导数, 使用更高级的优化算法, 而不是 梯度下降算法, 效率会更高。


# 6.7 多类别分类：一对多
Multiclass Classification_ One-vs-all 

## 6.7.1 例子I
(1)email 分为有不同的文件类型。
- work, friends, family, hobby
- 对应的y值 应该是y = 1, 2, 3, 4


(2)weather天气 
- sunny, cloudy, rainy
- y = 1, 2, 3

## 6.7.2 例子II
我们刚看了两个分类的问题, 但是现在的情况是要分成三个class

- 方法, 一类是一个function, 除了该类外, 其他均为1
- 我们通过下面图的方法, 拟合了三个分类器

$h_\theta^{(1)}(x)$
$h_\theta^{(2)}(x)$
$h_\theta^{(3)}(x)$

![image](https://wx2.sinaimg.cn/mw1024/0074cDOyly1gc2v9sz17ij30mc0xsjzh.jpg)

**`创建出来的模型`**
```math
h_\theta^{(i)}(x) = P(y=i | x;\theta)
```
```math
(i=1,2,3)
```

预测完成后的模型。
我们将新的值x, 带入到三个分类器中, 哪个分类器的值最大, 就是可能性最大, 我们最后将其分类至这里。
