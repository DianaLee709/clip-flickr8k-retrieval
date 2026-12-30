# CLIP Retrieval on Flickr8k

**图文双向检索与错误分析｜PyTorch**

给定一句英文描述，从 1,000 张图片中找出配对图。反过来，给定一张图片，从 5,000 条文本中找回任一配对描述。这个项目比较两个冻结的 CLIP 编码器，考察整体排名和细粒度语义匹配的差异。

## 结果

Flickr8k 测试分片，固定顺序，每图五条描述。指标为 Recall@K，单位为百分比。

| 模型 | 文搜图 R@1 | R@5 | R@10 | 图搜文 R@1 | R@5 | R@10 |
|---|---:|---:|---:|---:|---:|---:|
| ViT-B/32 | **53.76** | **80.66** | **88.72** | **70.70** | **91.80** | **95.60** |
| RN50 | 51.10 | 78.42 | 87.52 | 69.30 | 90.80 | 95.50 |

ViT-B/32 在文搜图首位多命中 133 条描述，高 2.66 个百分点。但用 “a person wearing a red shirt” 搜图时，ViT-B/32 首位是红砖墙前穿黑衣的人，RN50 则找到了穿红衣的人。模型可能关联了颜色和背景，却未把颜色正确对应到衣服。

[8 条手写查询与首位结果审阅](examples/top1_review.csv) 对比物体、属性、动作和关系。这些查询只作定性分析，不计入上表。

完整推理输出见 [ViT-B/32](examples/ViT-B-32_1000.json) 与 [RN50](examples/RN50_1000.json)。本次在 CPU 上用本地权重、Python 3.13、PyTorch 2.10.0 和 PyArrow 21.0.0 重新推理，12 项 Recall 与课程记录一致，两个模型的 8 条示例首位行号也都与审阅表一致。下方依赖沿用课程版本，未在全新环境重新安装验证。

## 快速检查

在仓库根目录运行。只测试检索与评测逻辑时，仅需 Python 和 NumPy，无需模型权重。

```bash
python -m pip install numpy
python -m unittest discover -s tests -v
```

## 重跑模型

建议使用 Python 3.11 的独立环境。以下命令适用于 macOS 或 Linux。模型首次加载时会下载权重。若仅复跑评测，使用已有的对应测试分片与本地权重即可。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p data
curl -fL 'https://huggingface.co/datasets/jxie/flickr8k/resolve/56f58c967835f7c508d684f36bd7897cca9d7634/data/test-00000-of-00001-42a2661d12c73e48.parquet' -o data/test.parquet
python run.py --model ViT-B/32 --limit 20 --query 'a person wearing a red shirt'
python run.py --model both --limit 1000
```

- 默认 CPU，使用 4 个 PyTorch 计算线程。小样本命令只验证流程，不能和完整测试集比较。
- 可通过 --data、--weights、--output、--batch-size 指定测试分片、权重目录、输出目录和批大小。入口先校验数据文件摘要。
- 默认输出 runs/ViT-B-32_1000.json 和 runs/RN50_1000.json。每份包含双向 Recall 和示例的前五张图行号与相似度。图片行号从 0 开始。相同输出目录下同模型同规模的结果会覆盖，保留多轮记录时请换输出目录。

## 评测逻辑与范围

[run.py](run.py) 批量编码图像与文本。[retrieval.py](retrieval.py) 对向量做 L2 归一化后计算余弦相似度，并按稳定顺序排序。文搜图以单张配对图为真值，图搜文以任一配对描述进入前 K 为命中。计算完整相似度矩阵，适合这组基准的规模。

由香港城市大学 CS5489 小组课程项目中的个人工作整理而来。本人负责两套检索基线、双向评测和错误案例分析。本版本合并运行入口，补充独立测试，未包含组员开发的网页、共享 PCA 实验或课程提交材料。没有微调模型，未使用 FAISS 或额外的视觉语言重排模型。

## 数据与引用

- [Flickr8k 论文](https://doi.org/10.1613/jair.3994) 和 [固定版本数据分片](https://huggingface.co/datasets/jxie/flickr8k/tree/56f58c967835f7c508d684f36bd7897cca9d7634/data)
- [CLIP 论文](https://proceedings.mlr.press/v139/radford21a.html) 和 [OpenAI CLIP 实现](https://github.com/openai/CLIP)

图片、数据集与预训练权重不随仓库分发。
