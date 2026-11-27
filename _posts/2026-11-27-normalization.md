---
title: "Transformer 中的归一化"
description: "从 Post-Norm 到 Pre-Norm，从 LayerNorm 到 RMSNorm。"
math: true
---

原文：[《浅谈 Transformer 的初始化、参数化与标准化》](https://kexue.fm/archives/8620) · [《为什么 Pre Norm 的效果不如 Post Norm？》](https://kexue.fm/archives/9009)

## 一、从 Post-Norm 到 Pre-Norm

Pre-Norm 和 Post-Norm 的式子分别为

$$
\text{Pre-Norm}\qquad
x_{t+1}=x_t+F_t\bigl(\operatorname{Norm}(x_t)\bigr).
\tag{1}
$$

$$
\text{Post-Norm}\qquad
x_{t+1}=\operatorname{Norm}\bigl(x_t+F_t(x_t)\bigr).
\tag{2}
$$

对于 Post-Norm，假设初始化时 $$x_t$$ 和 $$F_t(x_t)$$ 的方差均为 $$1$$，相加后的方差为 $$2$$。Normalization 把方差降为 $$1$$，可近似为

$$
x_{t+1}\approx\frac{x_t+F_t(x_t)}{\sqrt{2}}.
$$

递归得

$$
x_l\approx
\frac{x_0}{2^{l/2}}
+\frac{F_0(x_0)}{2^{l/2}}
+\frac{F_1(x_1)}{2^{(l-1)/2}}
+\cdots
+\frac{F_{l-1}(x_{l-1})}{\sqrt{2}}.
$$

越靠前，权重越小。

对于 Pre-Norm，展开有

$$
x_l
=x_0+F_0(x_0)
+F_1(x_1/\sqrt{2})
+F_2(x_2/\sqrt{3})
+\cdots
+F_{l-1}(x_{l-1}/\sqrt{l}).
$$

显然，Post-Norm 的问题大大减轻了，梯度可以更好地传回浅层。

## 二、从 LayerNorm 到 RMSNorm

令 $$\boldsymbol{x}=(x_1,\ldots,x_d)$$

**LayerNorm**

$$
\mu=\frac{1}{d}\sum_{j=1}^{d}x_j,
\qquad
\sigma^2=\frac{1}{d}\sum_{j=1}^{d}(x_j-\mu)^2.
$$

$$
y_i=\gamma_i\frac{x_i-\mu}{\sqrt{\sigma^2+\varepsilon}}+\beta_i.
$$

**RMSNorm**

$$
y_i=\gamma_i\frac{x_i}{\sqrt{\frac{1}{d}\sum_{j=1}^{d}x_j^2+\varepsilon}}.
$$

上面的 $$\gamma_i$$、$$\beta_i$$ 都是可训练的。

LayerNorm 先把均值和方差拉回到 $$N(0,1)$$，再缩放、平移。RMSNorm 实际上非常类似于 $$L_2$$ 归一化。二者最大的差别在于，RMSNorm 去掉了中心化。
