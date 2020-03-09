>[第1周](http://www.ai-start.com/ml2014/html/week1.html#header-n0)

```python
"""
1.1 欢迎

1.2 机器学习是什么？

1.3 监督学习
- Supervised Learning
- data with labels

1.4 无监督学习
- Unsupervised Learning
- data without labels

"""
2020.03.09 review
```

# 1.2 机器学习是什么

1. **supervised learning**
- teach computers how to do the learning 
监督学习: 告知机器如何学习


2. **unsupervised learning**
- learn by themselves
无监督学习: 机器自己学习


***


# 1.3 监督学习 
Supervised Learning

```python
Supervised learning problems are categorized into "regression" and "classification" problems. 

# In a regression problem
we are trying to predict results within a 'continuous' output.

# In a classification problem
we are instead trying to predict results in a 'discrete' output.
```

### 1.3.1 分类或回归问题
regression / classification problem

- **regression problem**: try to predict a **continuous value output**.
回归问题: 预测一个**连续值的输出值**
![image](https://user-images.githubusercontent.com/13708045/73606032-a61b0180-45e0-11ea-9a9e-424b63feabff.png)

- **classification problem** Given by the dataset, and have a defined value, and machine learning help you to predict what is the **probability**?
分类问题: 给定一组数据集, 有一个待预测值, 机器学习帮助我们是否可预测到发生时间的**可能性**?
![image](https://user-images.githubusercontent.com/13708045/73606037-bf23b280-45e0-11ea-8bed-2f1f8d8ee7b7.png)


***



# 1.4 无监督学习

```python
# Unsupervised learning 
allows us to approach problems with little or no idea what our results should look like. 

We can derive structure from data where we don't necessarily know the effect of the variables.
```

简单的说, 不同于监督学习, 非监督学习就是一堆数据, 我也不知道怎么办, 通过一定的方法(并未给定), 如何自动的从中找到规律或者分类。

**提前给出的标签 `label` 为分类classification(supervised), 否则为聚类cluster (unsupervised)**

### 1.4.1 Example I
[Link: Google News](https://news.google.com/?hl=en-US&gl=US&ceid=US:en)

- cluster algorithm
put them into different groups and each group have their own features which is not the same to others.

例如google news
![screenshot_meitu_1](https://user-images.githubusercontent.com/13708045/73633451-b9d66e80-4699-11ea-81eb-c14e8f286956.jpg)

The example indicates that one subject about virus and many topics below.


### 1.4.2 Example II
- QQ音乐的音频识别
- 或者 韩国的音乐 音乐消音

