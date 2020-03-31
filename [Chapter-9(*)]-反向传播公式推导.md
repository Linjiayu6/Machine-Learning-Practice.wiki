
> [李宏毅的课程 youtube](https://www.youtube.com/watch?v=ibJpTrp5mcE&list=PLJV_el3uVTsPy9oCRY30oBPNLCo89yu49&index=12)

# 1. calculus - Chain Rule
微积分 - 链式法则
![image](https://wx2.sinaimg.cn/mw690/0074cDOyly1gc5ajfvhp6j310u0tajzh.jpg)

# 2. 代价函数
C = (预测值a1 - 训练值y1) + (预测值a2 - 训练值y2) + ....

如果想代价函数最小的话, 需要导数为最小

导数最小, 那么决定因素就是 $weights = \theta$ 权重

![img](https://wx1.sinaimg.cn/mw690/0074cDOyly1gc5ajge4hgj31400u0wxa.jpg)

**`如何平衡权重的大小`?**

# 3. 单个结构 例子
- 特征值: x1, x2 (x0 = 1)
- bias: 专属x0的 特殊weight
- weights: 权重
- z: 如何得来, 公式需要知道哦
- activiation: 简称a, a = g(z)
- g: sigmoid function


## 3.1 `z和w, 求导关系` $dz / dw_1 = x_1$
$z = x_1w_1 + x_2w_2 + b$
$dz / dw_1 = x_1$
$dz / dw_2 = x_2$
![img](https://wx1.sinaimg.cn/mw1024/0074cDOyly1gc5ar59o74j319c0iwb29.jpg)


**关系: `dz / dw1 = 上一层 x1 (输出值 a1)`**

## 3.2 `a和w (神经元输出和某权重) 求导关系` $da / dw_1 = (g)' x_1$

$dz / dw_1 = x_1$
**`a和z的关系:`** $a = g(z)$

下面图说明的是: **$da / dw_1 = (g)' x_1$**

![img](https://wx3.sinaimg.cn/mw1024/0074cDOyly1gc5ar59xjhj30q00v2e81.jpg)


# 4. `多层结构关系`
- 比#3例子 - 多了后面a2, a3的结构
- 代价函数 C
- **$dC / dz_1$ `?????`**

从后往前推导(向后传播的关系)

(C对 神经元1 的偏导 * 连线的权重1) + (C对 神经元2 的偏导 * 连线的权重2) * (sigmoid)‘

![image](https://wx4.sinaimg.cn/large/0074cDOyly1gc5b1bdlabj30u00xsakn.jpg)

图片看着清晰些
![](https://wx2.sinaimg.cn/mw1024/0074cDOyly1gc5ajfqm5wj315o0u04qp.jpg)
![](https://wx4.sinaimg.cn/mw1024/0074cDOyly1gc5ajftmf8j313m0q019e.jpg)
![](https://wx3.sinaimg.cn/mw1024/0074cDOyly1gc5ajfw8plj316u0u0b29.jpg)



# 4. `总结`
![](https://wx3.sinaimg.cn/mw1024/0074cDOyly1gc5ajg7oluj312v0u01kx.jpg)

$dC/dw = dC / dz * dz / dw$
$dz / dw = a$ (神经元激活值)

$dC/dw = dC / dz * a$