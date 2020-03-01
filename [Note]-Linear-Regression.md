>[Link: 实践 线性回归基础篇之预测鲍鱼年龄](https://zhuanlan.zhihu.com/p/31860100)

# 1. 模型运算回顾
![image](http://wx3.sinaimg.cn/mw1024/0074cDOyly1gceiogskpgj31400u0q77.jpg)


# 2. dataset 数据处理
![image](http://wx1.sinaimg.cn/mw1024/0074cDOyly1gceiogsbvwj31400u0go1.jpg)

# 3. 模型建立
![image](http://wx1.sinaimg.cn/mw1024/0074cDOyly1gceiogs8xsj31400u0q5l.jpg)
`Y = X.T * w`

# 4. 矩阵求导
>[Link: Coursera 4.7 正规方程及不可逆性](http://www.ai-start.com/ml2014/html/week2.html#header-n55)
>[Link: 最小二乘法线性回归：矩阵视角](https://zhuanlan.zhihu.com/p/33899560)

`dW = (X.T * X).I * (X.T * Y)`

![image](http://wx4.sinaimg.cn/mw1024/0074cDOyly1gceiogsfl8j30u01400vc.jpg)
