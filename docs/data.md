# 数据来源、引用和使用边界

本项目采用公开研究基准。仓库保存程序、实验参数、指标、来自公开基准的标签、数组行号和逐图得分。行号只用于对应公开文件里的位置。没有随仓库上传影像、个人导入文件、学校报告或演示文稿。原始数据在本机按需准备，文件地址与 SHA-256 见 [sources.json](../sources.json)。

## 儿童胸片及内部划分

- [Kermany 等，Cell 2018](https://pubmed.ncbi.nlm.nih.gov/29474911/) 与 [Mendeley Data 原始影像记录](https://data.mendeley.com/datasets/rscbjbr9sj/2)。
- [Yang 等，MedMNIST v2，Scientific Data 2023](https://doi.org/10.1038/s41597-022-01721-8)，[官方数据页](https://medmnist.com/)，[Zenodo 10519652](https://zenodo.org/records/10519652) 和 [MedMNIST 数据说明及标签索引](https://github.com/MedMNIST/MedMNIST/blob/main/medmnist/info.py)。
- 原版使用 PneumoniaMNIST-64，MD5 为 `8f4eceb4ccffa70c672198ea285246c6`。高分辨率数据使用 [PneumoniaMNIST 224 像素镜像](https://huggingface.co/datasets/danjacobellis/pneumoniamnist_224)，转换为 128 像素输入。保留原分区，按训练、验证、测试顺序检查 64 像素数组，重复项保留首次出现者。

| 分区 | 原始图数 | 排除重复 | 正常 | 肺炎 | 实际图数 |
|---|---:|---:|---:|---:|---:|
| 训练 | 4,708 | 18 | 1,213 | 3,477 | 4,690 |
| 验证 | 524 | 8 | 135 | 381 | 516 |
| 测试 | 624 | 3 | 234 | 387 | 621 |

原始文件不含可用于复核的患者编号，像素去重不能证明患者级隔离。早期探索已查看该基准测试结果，重复评估也不能替代独立外部验证。

## 深圳正常图和跨来源测试

- [Jaeger 等，两套公开胸片资料](https://lhncbc.nlm.nih.gov/LHC-publications/PDF/pub9356.pdf)，[深圳图像镜像](https://huggingface.co/datasets/Famatsu123/montgomery-shenzhen-tuberculosis-cxr)。感谢美国国家医学图书馆、深圳市第三人民医院及原研究与数据整理人员。按文件编号选择前 64 张正常类图，前 20 张补充训练，后 44 张留出检查。此子集来源与新增训练样本相同，数量小，只有正常类。项目保存公开文件地址和相应统计结果，数据使用遵循原发布方条款。
- [Wang 等，CVPR 2017](https://openaccess.thecvf.com/content_cvpr_2017/html/Wang_ChestX-ray8_Hospital-Scale_Chest_CVPR_2017_paper.html) 和 [ChestMNIST 224 像素镜像](https://huggingface.co/datasets/danjacobellis/chestmnist_224)。从 NIH ChestX-ray14 对应的 ChestMNIST 官方测试分区取 22,433 张中的 12,170 张。索引 6 的肺炎标签为 1 则纳入阳性组，允许同时带有其他标签。对照组只取 14 项全零的图，排除其余 10,263 张。标签为报告提取的弱标签，不能把全零解释为临床确认无异常。
- 新版的 516 张儿童验证图分成三份，每份 45 张正常、127 张肺炎。按顺序用于选模、拟合逻辑映射、选阈值。NIH 测试标签没有进入两种模型的训练和阈值选择。独立外部评估后，使用 NIH 验证分区的 6,210 张另做探索性映射，保持原决策边界；结果见 [local_NIH.json](../upgrade/local_NIH.json)。
- 指标中的 Brier 分数按均方误差计算，ECE 使用十个等宽概率区间，对区间内平均阳性分数与对应标签比例之差的绝对值按组大小加权。可参考 [Guo 等，ICML 2017](https://proceedings.mlr.press/v70/guo17a.html)。

## 许可

原创程序和项目文档按 [MIT](../LICENSE) 发布。仓库的代码许可不替代第三方数据许可。MedMNIST 将本项目使用的 PneumoniaMNIST 和 ChestMNIST 标记为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本项目对公开标签作了索引筛选、去重、二分类分组，并生成相应的预测和评估结果。再利用相关内容时请保留相应署名、链接与处理说明。

本项目仅供研究与教学。不能据此判断个人是否患病，不能将这些样本的结果直接推广至其他人群或采集机构。
