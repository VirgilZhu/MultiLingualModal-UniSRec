# 文本驱动的跨域推荐模型——                   UniSRec 复现与跨语言双模态融合

> **小组成员：**朱维清，林童奕凡，李莲鑫，谷杰

---

[TOC]

## 研究动机

​	关注推荐系统的跨域推荐与多模态推荐方向，查询到 [TPAMI 2024 NineRec](https://github.com/westlake-repl/NineRec) 与 [NIPS 2022 Tenrec](https://github.com/yuangh-x/2022-NIPS-Tenrec) 两个推荐系统的开源 large-scale multipurpose benchmark dataset，在 2 个 benchmark 中查阅到很多经典推荐模型与多模态、多任务、冷启动、迁移学习等细分方向的前沿推荐模型。

​	其中，从 ID-based 到 LLM-based 可迁移推荐系统研究吸引了我们的注意。从基于 ID 的可迁移推荐系统的鼻祖 [PeterRec](https://arxiv.org/abs/2001.04253)，到基于模态信息的可迁移推荐系统，如 [TransRec](https://arxiv.org/abs/2206.06190) 与 [NineRec](https://arxiv.org/abs/2309.07705) 等，展现出结合模态信息的推荐系统的极大潜能。

### Inspiration

#### UniSRec
​	[UniSRec](https://arxiv.org/pdf/2206.05941) 针对序列推荐场景，对**序列表征学习（SRL）**提出新方法。大多数现有的 SRL 方法依赖于明确的商品 ID 来开发序列模型，但由于显式建模商品 ID ，这些方法很难迁移到新的推荐场景中，且在冷启动场景表现不佳。UniSRec **利用商品的相关描述文本来学习跨不同推荐场景的可迁移表征**。

+ 为了学习**通用商品表征**，设计了一种基于**参数白化**和**混合专家增强适配器**的轻量级商品编码架构。

+ 为了学习**通用序列表征**，通过对**多域负样本**进行采样来引入**序列—序列**与**序列—商品**的**预训练任务**。通过预训练的通用序列表征模型，可以有效地迁移到新的推荐领域或平台。

> UniSRec 拓展点——**预训练与微调数据集只包含英文文本**：
>
> 1. 基于 UniSRec 的框架进一步实现**中文商品信息学习**与中英文迁移学习；
> 2. 进一步学习商品图片信息，**实现图片 + 文本双模态融合与跨模态迁移学习**；
> 3. 使用一个包含中文文本、英文文本和图片模态的数据集进行下游数据集微调。

#### NineRec
​	[NineRec](https://arxiv.org/abs/2309.07705) 提出了迄今为止推荐系统领域规模最大最多样的**多模态迁移学习数据集**，包括一套大规模预训练数据集和九个下游场景数据集。
​	论文设计大规模实验评估了多种经典推荐架构（SASRec，BERT4Rec，NextItNet，GRU4Rec）与物品编码器（BERT，Roberta，OPT，ResNet，Swin Transformer）的迁移表现，并验证了端到端迁移（End-to-End）与两阶段迁移（Two-stage）对于迁移推荐的影响。

+ **数据集包含中文文本、英文文本和图片模态。**

## UniSRec 解读

### 模型框架

![图片1](./image/图片1.png)

#### MoE-enhanced Adaptor

> **目的：学习通用商品表示**，加强跨域推荐能力。

<img src="./image/图片8.png" alt="图片8" style="zoom:60%;" />

1. 预训练语言模型 **PLM 进行文本商品编码**（UniSRec 原文采用 BERT 对英文文本进行编码）：

<img src="./image/图片2.png" alt="图片2" style="zoom:60%;" />

2. MoE 中使用**参数白化 PW 作为 experts 进行语义转换**，解决 **BERT 构建的非平滑各向异性语义空间**的问题。同时，不采用传统基于均值与方差的参数白化方法，而是使用一个可学习的线性变换模块作为 expert，以此来学习跨域商品的描述文本：

<img src="./image/图片3.png" alt="图片3" style="zoom:60%;" />

3. 通过门控路由 Gating Router 进行**域融合**，加权求和各个 PW expert 的输出；
4. UniSRec 主体继承了 SASRec（代码中可见 UniSRec 类继承了 SASRec 类），实现了类似 SASRec 的自注意力序列编码，区别是传入的 x 并非只是商品 ID 的编码，而是上述 MoE Adaptor 返回的商品文本信息编码：

<img src="./image/图片4.png" alt="图片4" style="zoom: 60%;" />

#### 对比学习预训练

> **目的：**通过两个不同对比学习任务进行预训练，**学习通用序列表示**。

<img src="./image/图片9.png" alt="图片9" style="zoom:60%;" />

1. **序列—商品对比学习**：

   + 正例：下一个商品是本领域
   + 负例：下一个商品是其他领域

   <img src="./image/图片5.png" alt="图片5" style="zoom:60%;" />

2. **序列—序列对比学习**：

   + 正例：数据增强，seq1 随机丢弃 item 或 item 文本单词获取 seq2

   + 负例：其他领域序列

     <img src="./image/图片6.png" alt="图片6" style="zoom:60%;" />

3. 多任务学习，联合对比损失：

   <img src="./image/图片7.png" alt="图片7" style="zoom:60%;" />

#### 双情景 PEFT

> **目的：**在不同下游场景中，采用合适的商品特征学习与推荐模式，在微调过程中验证 UniSRec 预训练后，在跨域推荐与冷启动场景的推荐能力。

<img src="./image/图片10.png" alt="图片10" style="zoom:60%;" />

+ **Inductive PEFT**：新商品很多的场景，计算下一商品概率：

  <img src="./image/图片11.png" alt="图片11" style="zoom:50%;" />

+ **Transductive PEFT**：大部分是旧商品的场景，在进行商品信息表示的过程中，除了商品文本，加入商品 ID，以此加入本领域商品的特征信息，计算下一商品概率：

<img src="./image/图片12.png" alt="图片12" style="zoom:50%;" />

### 原论文实验

> ​	为了验证 UniSRec 的迁移性，文章采用了跨域和跨平台（Online Retail 数据集作为新平台）两种实验设置，且**预训练数据与下游的六个数据集均没有用户 / 商品重叠**，模拟跨域推荐、冷启动场景。
>
> ​	将 Amazon 2018 数据集的 5 个 domain（Food, Home, CDs, Kindle, Movies）用于预训练，并将这一个预训练的 UniSRec 模型在各个下游数据集上微调。

![图片13](./image/图片13.png)

+ 可见，**transductive PEFT** 模式下往往能取得更好的推荐效果，模型能通过商品 ID 与商品文本信息相结合，更好的学习本领域商品信息，**构建具有良好泛化性的通用商品表示、通用序列表示**。

## 跨语言双模态 UniSRec

### MultiModalUniSRec

+ **图像模态处理**

​	基于 UniSRec 基础框架，添加**图像处理模块 Image Encoder**：

​	采用 ResNet18、MobileNetV3 等预训练模型作为图像编码器，学习商品图片特征，并通过 Projection 对齐图像特征维度与经过 MoE Adaptor 处理后的中英文文本特征维度（hidden_size）。

![图片14](./image/图片14.png)

> ​	图像特征与文本特征传入 MHA 中进行自注意力计算，**融合双模态特征**，并传入各自模态的 MoE Adapter，**进行更细粒度的特征提取**，学习更通用、更具泛化性的商品表示。

### MultiLingualModalUniSRec

>  基于 MultiUniSRec 双模态框架，进一步加入中文文本编码与跨语言、跨模态特征学习优化。

+ **中文文本处理：**参考原论文 English PLM 为 BERT 的实现，采用 BERT-chinese-base 作为中文文本编码 PLM，在数据集加载过程中预计算了中文文本嵌入。

  <img src="./image/图片18.png" alt="图片18" style="zoom:40%;" />

+ 下游任务 raw 数据集预处理后的微调数据集文件（以 `Bili_Food` 为例）：

  <img src="./image/图片19.png" alt="图片19" style="zoom:40%;" />

#### MultiLingualModalUniSRec  PEFT  框架

![图片15](./image/图片15.png)

+ 与 English text features 的处理方式相同，Chinese text embedding 需要传入 UniSRec 基本框架中进行前向传播，其中通过 **Transformer Encoder** 进行 MHA 自注意力计算，获得 Chinese text features，并分别经过各自 MoEAdaptor 进行通用商品特征学习与 embedding_size -> hidden_size 的转化；

+ **跨语言学习 + 跨模态融合实现：**English text features、Chinese text features、image features 拼接在一起，将 combined features 传入 Cross-Modal-MHA，计算各自模态结合后的自注意力，再提取出原模态的部分，传入 Multi-MoE-Adaptor 中各自的 Expert；

  <img src="./image/图片16.png" alt="图片16" style="zoom:40%;" />

+ 最后将融合了双语言文本、双模态信息的张量作为这次前向传播的序列特征输出，用来与测试序列中经过 multi_modal_adaptor 融合的 English text features、Chinese text features、image features 计算损失函数，更新模型参数。

<img src="./image/图片17.png" alt="图片17" style="zoom:40%;" />

> ​	整个微调流程采用 **transductive PEFT** 的设置，且**冻结了 Image Encoder、Position Embedding、Transformer Encoder 的参数更新，只微调所有的 MoE Adaptor** 。

## 实验结果

+ **数据集：**[NineRec](https://github.com/westlake-repl/NineRec)

> ![图片21](./image/图片21.png)

+ **实验结论：**

  1. 成功复现 UniSRec，在 NineRec Benchmark 上的表现大体优于 SASRec；

  2. 实现了双模态的 MultiModalUniSRec 的 PEFT 结果相对于 vanilla UniSRec 提升并不明显，经过观察，原因大体与图片模态处理有关，并在 MultiLingualModalUniSRec 中予以优化；

  3. 基于 MultiModalUniSRec 实现了**双语言与双模态的 MultiLingualModalUniSRec** 相对 vanilla UniSRec **在所有下游任务均有显著提升**；

  4. 经过验证，将 Image Encoder 从 Resnet50 换成 Resnet18，再换成 MobileNetV3， **Image Encoder 的复杂度适量减小，对图片特征学习与双模态融合影响并不明显**。

  5. **关键结论：**

     > ​	**MultiLingualModalUniSRec 成功融合了中文、英文文本与图片模态，模型成功学习到了跨语言与跨模态的特征，在单一数据集上的推荐效果极佳。**
  
+ 微调训练日志示例（以 MultiLingualModalUniSRec 在 `Bili_Food` 数据集上微调训练为例）：

  ![图片20](./image/图片20.png)

## 项目总结

#### 项目亮点

> 1. **MultiLingualModalUniSRec 成功融合了中文、英文文本与图片模态，模型成功学习到了跨语言与跨模态的特征，在单一数据集上的推荐效果极佳。**
> 2. **最终模型参数仅有 5M，基于 UniSRec 进行拓展后仍然维持原模型的轻量化框架。**
> 3. **多模态推荐模型这一前沿方向产出了大量优秀的工作，通过查阅推荐系统领域前沿研究综述、了解推荐系统框架的演变历史、参考优秀 Benchmark 工作并获得灵感，进而完成本次课设，本小组具有优异的创新思维与科研实践能力。**

#### To be continued

> 1. **MultiLingualModalUniSRec 的跨语言与跨模态迁移学习能力验证**；
>
> 2. **MultiLingualModalUniSRec 在跨域推荐任务中对于双语言、双模态特征的学习与泛化能力验证**；
>
> 3. **跨模态机制优化：**
>
>    + 当前多模态特征融合采用直接拼接 + MHA 的朴素方法，没有考虑**中英文特征的语义对齐研究**
>
>    + 文本 + 图片的跨模态门控机制实现也较为朴素。

#### 重要文件

1. 数据预处理：`dataset/preprocessing/process_multilingual_bili.py`
2. 数据集读取：`data/multilingualmodal_dataset.py`
3. 训练日志：`log/`
4. 微调训练配置文件：`props/multilingualmodal_finetune.yaml`
5. 模型文件：`saved/`
6. 微调启动文件：`/multilingualmodal_finetune.py`
7. **UniSRec、MultiModalUniSRec、MultiLingualModalUniSRec 模型定义文件：`/unisrec.py`**

#### 项目复现

1. 终端根目录运行 `pip install -r requirements.txt` 安装环境依赖；

2. 下载 [google-bert/bert-base-chinese](https://hf-mirror.com/google-bert/bert-base-chinese/tree/main) 与 [google-bert/bert-base-uncased](https://hf-mirror.com/google-bert/bert-base-uncased/tree/main) 模型文件与 tokenizer 文件，下载 [timm/mobilenetv3](https://hf-mirror.com/timm/mobilenetv3_small_100.lamb_in1k/tree/main) 模型文件，将三者分别放在 `saved/bert-base-chinese` 、`saved/bert`、`saved/mobilenetv3`目录下；

3. 下载 [NineRec Downstream dataset](https://drive.google.com/file/d/15RlthgPczrFbP4U7l6QflSImK5wSGP5K/view)，解压后存放在 `dataset/raw` 目录下；

4. 在 `dataset/preprocessing` 目录运行对应指令，对 raw 数据集进行预处理：
   ```bash
   $ python process_multilingual_bili.py --dataset XXXX --input_path ../raw/XXXX
   ```

5. 在根目录运行对应指令，进行一次 MultiLingualModalUniSRec 参数微调训练：
   ```bash
   $ python multilingualmodal_finetune.py --dataset XXXX
   ```