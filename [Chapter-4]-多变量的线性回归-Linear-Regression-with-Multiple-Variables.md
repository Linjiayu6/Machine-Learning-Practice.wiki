[学习课程](http://www.ai-start.com/ml2014/html/week2.html)
[MIT: PPT](https://d3c33hcgiwev3.cloudfront.net/_7532aa933df0e5055d163b77102ff2fb_Lecture4.pdf?Expires=1584057600&Signature=a83ZTUWTIyi~1kKNYpB7ZOA8fVC6Kp~5oZiq-TB-T~7zyYLA9CkBnWOHdEP6SpszfCEYr2yceDw0UkZlm05030DX1ZKoKjHYmTeD2zpFXMFALiJZrl9-ehkaID8RTYW1GCIewICkWH-iQOcc9Ka59Zk6-tzfN~RKjDKnsfgC0PE_&Key-Pair-Id=APKAJLTNE6QMUY6HBC5A)

```
4.1 多维特征

4.2 * 多变量梯度下降
- 梯度下降算法

4.3 * 梯度下降法实践1-特征缩放
- 从数据出发
- feature scaling
- mean normalization

4.4 * 梯度下降法实践2-学习率
- 从学习率出发
- 画 迭代次数 和 J 代价函数的 关系图

4.5 特征和多项式回归

4.6 * 正规方程
- 例子说明

4.7 * 正规方程及不可逆性
- 公式推导

```


# 4.1 多维特征
$x_j^{(i)}$ 第i个样本的, 第j个特征值 (value of feature j in the ith training example)

- m: the number of training examples
- n: the number of features

$h_{\theta}(x) = \theta_0 + \theta_1x_1 + \theta_2x_2 + ... + \theta_nx_n$
$=\theta^T x$

$x$: features(inputs) 特征值 (样本输入值)
$\theta$: parameters 参数

***

# 4.2 * 多变量梯度下降
Gradient Descent for Multiple Variables

![image](https://wx1.sinaimg.cn/mw1024/0074cDOyly1gcqc1sl9mpj31920q2k5q.jpg)

***

# 4.3 *  梯度下降法实践1 - 特征缩放

```python
Speed up gradient descent：

"feature scaling": 特征值缩放
"mean normalization": 均值归一化处理
```


### 4.3.1 Feature Scaling
```python
"每个特征向量x, 都缩小范围到 -1 ~ 1 之间"
梯度下降速度会更快。
```
![image](https://wx3.sinaimg.cn/mw1024/0074cDOyly1gcqc1smj29j311g0lato3.jpg)

### 4.3.2 mean normalization 
均值归一化处理

$x_1 = (x_1 - \mu_1) / s_1$
- $\mu_1$: mean = 所有x值均值
- $s_1$: $x_{max}-x_{min}$

![image](https://wx4.sinaimg.cn/mw1024/0074cDOyly1gcqc1sft1gj30ze0kuwq8.jpg)


### 4.3.3 例子
![image](https://wx3.sinaimg.cn/mw1024/0074cDOyly1gcqc1seknmj31000kgdin.jpg)


***

# 4.4 * 梯度下降法实践2 - 学习率 $\alpha$

```python
"Debugging gradient descent"

实践: 画 "[迭代次数] 和 [代价函数的关系图]"

这样你就可以观察到, alpha是否有效, 是需要小些, 还是大点。

alpha 太小, slow to converge 太慢了去收敛。
```

可以从图上看到, 在迭代300次后, 怎么训练, 都不会减少了。
![image](https://wx4.sinaimg.cn/mw1024/0074cDOyly1gcqc1sq43qj315y0u04qp.jpg)

***

# 4.5 特征和多项式回归
Features and Polynomial Regression

### 4.5.1 例子
例如: 放价的预测, x1=frontage, x2 = depth, 我们不能简单的就将x1,x2作为特征值, 因为对于该例子来说, area = x1 * x2 是房子的面积, 更能代表预测的特征值。
![image](https://wx3.sinaimg.cn/mw1024/0074cDOyly1gcqc1sq90qj31rd0u0npd.jpg)


### 4.5.2 polynomial regression

例如:
$\theta_0 + \theta_1x + \theta_2x^2 + \theta_3x^3$


***

# 4.6 * 正规方程 Normal Equation

### 4.6.1 实践说明
![1](https://wx3.sinaimg.cn/mw1024/701c57e5ly1gc1hnjtczdj20u0140kjo.jpg)

![1](https://wx2.sinaimg.cn/mw1024/701c57e5ly1gc1hnk2kcxj20u0140qv8.jpg)

### 4.6.2 习题
![image](https://wx3.sinaimg.cn/mw1024/0074cDOyly1gcqc1slc10j31710u042q.jpg)

### 4.6.3 梯度下降 vs 正规方程
![image](https://wx4.sinaimg.cn/mw1024/0074cDOyly1gcqc1sssulj320b0u0e81.jpg)

***

# 4.7 * 正规方程推导

### 4.7.1 $\theta$ 推导
![正规方程推导公式1](https://wx1.sinaimg.cn/large/0074cDOyly1gcnpts2ofmj30u014bu0y.jpg)

$\sum_{i=1}^m (X\theta - y)^2$

$z = X\theta - y$

=> if $z = [[1], [2], [3]]$ => 目标为 $[[1], [4], [9]]$

$\sum_{i=1}^m z^2 = z^T z$


### 4.7.2 $\theta$ 推导 + $\lambda$ regularization
![正规方程推导公式2](https://wx1.sinaimg.cn/large/0074cDOyly1gcnptrx8foj31810u0hdt.jpg)