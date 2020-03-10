```
>[第1周](http://www.ai-start.com/ml2014/html/week2.html#header-n0)

3.1 矩阵和向量

3.2 加法和标量乘法

3.3 矩阵向量乘法

3.4 矩阵乘法

3.5 矩阵乘法的性质

3.6 逆、转置

2020.03.10 review
```

***

# 3.1 矩阵和向量
Matrix and vectors

矩阵表达
![image](https://user-images.githubusercontent.com/13708045/74119152-39fc5700-4bf9-11ea-9df7-57ebce57cf6e.png)

矩阵值
![image](https://user-images.githubusercontent.com/13708045/74119148-3799fd00-4bf9-11ea-99ca-100e3fe9819f.png)

***

# 3.2 矩阵相加 和 标量乘法
Addition and Scalar Multiplication

![image](https://user-images.githubusercontent.com/13708045/74119178-60ba8d80-4bf9-11ea-9c48-77a1d0e51e93.png)

***

# 3.2 矩阵向量乘法
Matrix Vector Multiplication

### 3.2.1 计算
```python
横着 * 竖着

A * x = y
A的横着一组数据 和 x竖着的 组成完整的一个y样本
```
![image](https://user-images.githubusercontent.com/13708045/74119200-73cd5d80-4bf9-11ea-8f42-0128c55eef15.png)


### 3.2.2 应用

有一个预测房屋价格的假设函数 $y = -40 + 0.25x$ 有四个房子的sizes, 用矩阵相乘的思路去解决问题?

- 构建matrix
- 构建向量 y = -40 + 0.25x
- 疑问: 为什么是matrix i-hat = 1,1,1,1 因为对于向量来说, -40是个常量, 补1.
- 利用数学公式来反推, 如果想推算 2104, 带入公式是 y = -40 + 0.25 * 2104. 这个过程是不是跟矩阵方式一样。

```python
例子 很重要 !!!
```
![image](https://user-images.githubusercontent.com/13708045/74119220-8051b600-4bf9-11ea-8a79-ee73d198ec02.png)

**几何意义是: 某个向量x, 经过矩阵A变换, 变成向量v**

***

# 3.3 矩阵矩阵相乘
Matrix Matrix Multiplication

### 3.3.1 计算
![image](https://wx2.sinaimg.cn/mw1024/0074cDOyly1gcp5k78edkj30oa0bsab7.jpg)

3 * 2 matrix *  2 * 3 matrix = 2 * 2 matrix
![image](https://user-images.githubusercontent.com/13708045/74119230-8fd0ff00-4bf9-11ea-8d49-d3c80fbcae2b.png)
```python 
A = np.array(
    [
        [1, 3, 2],
        [4, 0, 1]
    ])

B = np.array([
    [1, 3],
    [0, 1],
    [5, 2]
])

print A.dot(B)
```

### 3.3.2 应用
有一个预测房屋价格的 3个假设函数
有四个房子的sizes 用矩阵相乘的思路去解决 针对3个假设函数, 预测价格?

matrix (vectors) 一列代表一个整体, 一行代表同一个参数(例如-40, 200, -150都是常量)

```python
例子 很重要 !!!
```
![image](https://user-images.githubusercontent.com/13708045/74119233-9495b300-4bf9-11ea-8d60-4ff138a18818.png)

# 3.4 矩阵相乘特性
Matrix Multiplication Properties

### 3.4.1 commutative 交换律不存在

- 3 * 5 = 5 * 3 交换律成立.
- 但是在矩阵中, 是不存在的, 该部分在线性代数学习有讲到。
```
交换律不成立
A * B != B * A
```

##### (1) 论证I
- A * B: B经过 A矩阵变换 成什么?
- B * A: A经过 B矩阵变换 成什么?
简单的例子是A是shear剪切, B是变换旋转, 不懂看视频 [Matrix multiplication as composition](https://www.bilibili.com/video/av6101231?p=5)

![image](https://user-images.githubusercontent.com/13708045/74125362-0ed13200-4c10-11ea-9b90-f2acec3230f5.png)

##### (2) 论证II
A: m * n matrix
B: n * m matrix

结果是不一样的
A * B = [m * n] * [n * m] = m * m matrix
B * A = [n * m] * [m * n] = n * n matrix

##### But
大部分情况下是交换律不行的, 还是有例外的
Identity: 基础向量矩阵是可以的。
![image](https://user-images.githubusercontent.com/13708045/74125368-12fd4f80-4c10-11ea-9d1d-2bda819c396d.png)


### 3.4.2 associative 结合律存在

```
结合律ok
A * (B * C) = (A * B) * C
```

- 3 * ( 2 * 5 ) = ( 3 * 2 ) * 5 
- 存在结合律, 不懂去看之前的笔记 或看这个视频[Matrix multiplication as composition]
- 因为矩阵相乘是有顺序的, A * B * C, 运算顺序 C -> B -> A, 运算顺序没有变化, 怎么结合都ok


***

# 3.5 Inverse and transpose

### 3.5.1 Inverse 逆矩阵
- 类似: 3 * ( 1 / 3 ) = 1
```
逆矩阵的含义是: 
矩阵A, 逆时针旋转90度, 成为矩阵B = 矩阵B, 顺时针旋转90度, 成为A一样的道理
```

$A (A^{-1}) = A^{-1} A = I (identity)$

![image](https://user-images.githubusercontent.com/13708045/74125404-2d372d80-4c10-11ea-8e25-7ebe5407ab9a.png)


### 3.5.2 Transpose 转置运算
![image](https://user-images.githubusercontent.com/13708045/74125412-31fbe180-4c10-11ea-8c26-b1d2e12b2239.png)

