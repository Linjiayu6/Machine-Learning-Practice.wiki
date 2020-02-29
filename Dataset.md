# 1. Dataset
<pre>
from sklearn import datasets
diabetes = datasets.load_diabetes()

data = diabetes.data
target = diabetes.target
</pre>

## 2. Data

3 * 10 matrix (10 features, get 3 rows)

**data[:3]**

<pre>
print(data[:3])
[
    [ 0.03807591  0.05068012  0.06169621  0.02187235 -0.0442235  -0.03482076 -0.04340085 -0.00259226  0.01990842 -0.01764613]
    [-0.00188202 -0.04464164 -0.05147406 -0.02632783 -0.00844872 -0.01916334 0.07441156 -0.03949338 -0.06832974 -0.09220405]
    [ 0.08529891  0.05068012  0.04445121 -0.00567061 -0.04559945 -0.03419447 -0.03235593 -0.00259226  0.00286377 -0.02593034]
]
</pre>

## 2.1 X = data[:3][:, :1]
**data[:3][:, :1]**

<pre>
[  
  [ 0.03807591]
  [-0.00188202]
  [ 0.08529891]
]
</pre>


## 2.2 X = data[:3][:1, :]
**data[:3][:1, :]**

<pre>
[
   [ 0.03807591  0.05068012  0.06169621  0.02187235 -0.0442235  -0.03482076 -0.04340085 -0.00259226  0.01990842 -0.01764613]
]
</pre>


# 3. Target
3 * 1 vector

[column: rows]
<pre>
print(target[:3])
[151.  75. 141.]
</pre>


# 4. Tranpose

**Y[:3].reshape((-1, 1))**

<pre>
print(target[:3])
[151.  75. 141.]
</pre>


<pre>
print(Y[:3].reshape((-1, 1)))
[
 [151.]
 [ 75.]
 [141.]
]
</pre>


# 5. X.shape
返回(2, 5) 说明, 有两行, 每行有5个元素

<pre>
import numpy as np
a = np.array([1,2,3])
# (3,)
print(a.shape)

b = np.array(
    [
        [1,2,3,33,100],
        [4,5,6,66,200]
    ]
)
# (2, 5)
print(b.shape)
# 2
print(b.shape[0])
# 5
print(b.shape[1])
</pre>


<pre>
import numpy as np
a = np.array([
      [
        [0, 1, 2, 0, 1, 2]
      ],
      [
        [0, 1, 2, 0, 1, 2]
      ]
    ])

# (2, 1, 6)
print(a.shape)
</pre>

# 6. Dot product
dH_dW = X.dot((Hypothesis - Y).T) / x_train_number

"""
derivative W: 2 * (y_predict_j - y_train) * x_j (only one)

          x1*(h1-y1) + x2*(h2-y2) + ...
          X = [
            [x1]
            [x2]
            ...
          ]
          Y = [y1, y2, ...]
          (H-Y)transpose = [
            [y1]
            [y2]
          ]
          X.dot((H-Y)transpose)


dH_dW = X.dot((Hypothesis - Y).T) / x_train_number
"""

# 7. np.zeros((10, 1))
np.zeros((10, 1))
<pre>
[[0.]
 [0.]
 [0.]
 [0.]
 [0.]
 [0.]
 [0.]
 [0.]
 [0.]
 [0.]]
</pre>

print(np.zeros((5, 2)))
<pre>
[[0. 0.]
 [0. 0.]
 [0. 0.]
 [0. 0.]
 [0. 0.]]
</pre>
