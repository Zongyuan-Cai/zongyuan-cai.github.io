---
title: "激活函数"
description: "相比传统 FFN，SwiGLU 增加了一个投影矩阵，并引入了乘性门控机制。"
math: true
---

**传统 FFN**

$$
\operatorname{FFN}(x)=W_2\,\operatorname{ReLU}(W_1x)
$$

**SwiGLU FFN**

$$
\operatorname{FFN}(x)=W_2\bigl[\operatorname{SiLU}(W_1x)\odot(W_3x)\bigr]
$$

其中，$$\odot$$ 表示逐元素相乘。

$$
\operatorname{SiLU}(x)=x\cdot\operatorname{Sigmoid}(x)=\frac{x}{1+e^{-x}}
$$

![SiLU 激活函数曲线]({{ '/assets/images/silu.png' | relative_url }}){: width="600" style="display:block; margin-inline:auto;"}

相比传统 FFN，SwiGLU 增加了一个投影矩阵，并引入了乘性门控机制。
