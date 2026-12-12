# 统一参考文献与资源目录

核查截止2026-12-07。以下均有原始论文、出版记录或官方资源支撑。作者采用已核实的作者名或首作者加等，未逐项复核的作者列表明确留空，引用时应从链接导出完整BibTeX。正式会议、期刊、官方版本更新及预印本分别标明。代码入口可访问不代表已运行复现，论文报告有代码不代表检查点已发布。具体证据层级见01、04、05。

## 基础模型与长期记忆

| 编号 | 题名、作者与状态 | 论文原始入口 | 代码或权重 |
|---|---|---|---|
| R01 | SAM 2: Segment Anything in Images and Videos，Nikhila Ravi等。2024预印本，ICLR 2025。SAM2.1为后续官方权重更新。 | [arXiv 2408.00714](https://arxiv.org/abs/2408.00714) | [Meta SAM2](https://github.com/facebookresearch/sam2) |
| R02 | SAM 3: Segment Anything with Concepts，Nicolas Carion等。2025-11-20 v1，2026-03-28 v2，ICLR 2026。 | [arXiv 2511.16719](https://arxiv.org/abs/2511.16719) · [OpenReview论文](https://openreview.net/pdf?id=r35clVtGzw) | [官方源码](https://github.com/facebookresearch/sam3) · [权重](https://huggingface.co/facebook/sam3) |
| R03 | SAM 3.1，Meta官方2026-03-27发布，R02附录H及仓库发布文档，独立检查点。 | [发布说明](https://github.com/facebookresearch/sam3/blob/main/RELEASE_SAM3p1.md) | [权重](https://huggingface.co/facebook/sam3.1) |
| R04 | Rethinking Space-Time Networks with Improved Memory Coverage for Efficient Video Object Segmentation，Ho Kei Cheng、Yu-Wing Tai、Chi-Keung Tang。STCN，NeurIPS 2021。 | [arXiv 2106.05210](https://arxiv.org/abs/2106.05210) | [STCN](https://github.com/hkchengrex/STCN) |
| R05 | XMem: Long-Term Video Object Segmentation with an Atkinson-Shiffrin Memory Model，Ho Kei Cheng、Alexander G. Schwing。ECCV 2022。 | [arXiv 2207.07115](https://arxiv.org/abs/2207.07115) | [XMem](https://github.com/hkchengrex/XMem) |
| R06 | RMem: Restricted Memory Banks Improve Video Object Segmentation，Zhou等。CVPR 2024。 | [CVF](https://openaccess.thecvf.com/content/CVPR2024/html/Zhou_RMem_Restricted_Memory_Banks_Improve_Video_Object_Segmentation_CVPR_2024_paper.html) | [作者项目](https://restricted-memory.github.io/) |
| R07 | SAM2Long: Enhancing SAM 2 for Long Video Segmentation with a Training-Free Memory Tree，Shuangrui Ding等。ICCV 2025。 | [CVF原文](https://openaccess.thecvf.com/content/ICCV2025/papers/Ding_SAM2Long_Enhancing_SAM_2_for_Long_Video_Segmentation_with_a_ICCV_2025_paper.pdf) | [SAM2Long](https://github.com/Mark12Ding/SAM2Long) |
| R08 | HFVOS: History-Future Integrated Dynamic Memory for Video Object Segmentation。IEEE TCSVT，2024在线发表。完整作者与卷期本次未逐项复核。 | [IEEE 10538289](https://ieeexplore.ieee.org/document/10538289/) | [HFVOS](https://github.com/L599wy/HFVOS) |
| R09 | Learning When and How to Update Memory for Video Object Segmentation，模型称CSNet（Change-Sensitive Network）。IEEE TPAMI，2026。完整作者、卷期本次未逐项复核。 | [PubMed索引](https://pubmed.ncbi.nlm.nih.gov/41989908/) | 本次未核实作者代码入口 |
| R10 | Putting the Object Back into Video Object Segmentation，Ho Kei Cheng等。Cutie，CVPR 2024。 | [CVF原文](https://openaccess.thecvf.com/content/CVPR2024/papers/Cheng_Putting_the_Object_Back_into_Video_Object_Segmentation_CVPR_2024_paper.pdf) | [Cutie](https://github.com/hkchengrex/Cutie) |
| R11 | A Distractor-Aware Memory for Visual Object Tracking with SAM2，Videnovic等。DAM4SAM，CVPR 2025。 | [CVF](https://openaccess.thecvf.com/content/CVPR2025/html/Videnovic_A_Distractor-Aware_Memory_for_Visual_Object_Tracking_with_SAM2_CVPR_2025_paper.html) | 以CVF原文作者入口获取，本次未实跑 |

## 手术分割与语言指代

| 编号 | 题名、作者与状态 | 论文原始入口 | 代码或数据 |
|---|---|---|---|
| R12 | ReSurgSAM2: Referring Segment Anything in Surgical Video via Credible Long-term Tracking，Haofeng Liu等。MICCAI 2025。 | [会议页面](https://papers.miccai.org/miccai-2025/0774-Paper0617.html) · [原文](https://papers.miccai.org/miccai-2025/paper/0617_paper.pdf) | [ReSurgSAM2](https://github.com/jinlab-imvr/ReSurgSAM2) |
| R13 | SAM2S: Segment Anything in Surgical Videos via Semantic Long-term Tracking，v1于2025-11发布。v2改名SurgSLOT，同一arXiv记录，2026-07-28更新，扩展至SAM3。完整作者从版本页导出，版本间不能视为两篇独立证据。 | [2511.16618版本页](https://arxiv.org/abs/2511.16618) · [v2](https://arxiv.org/abs/2511.16618v2) | [SurgSLOT](https://github.com/jinlab-imvr/SurgSLOT) · [项目](https://jinlab-imvr.github.io/SurgSLOT/) |
| R14 | ReMeDI: Refined Memory for Disambiguation of Identities with SAM3 in Surgical Segmentation，Valay Bundele、Mehran Hosseinzadeh、Hendrik P. A. Lensch。MICCAI 2026，方法简称ReMeDI-SAM3。 | [会议原文](https://papers.miccai.org/miccai-2026/paper/5016_paper.pdf) · [项目](https://valaybundele.github.io/remedi-sam3/) | [作者代码](https://github.com/cgtuebingen/remedi-sam3) |
| R15 | VigilSAM3: Reinforcement-Optimized Memory Gating for Ultra-Long Surgical Video Segmentation，Xincheng Yao、Yijun Yang、Zhuojin Song、Kangwei Guo、Haisu Tao、Jian Yang、Lei Zhu。MICCAI 2026，LNCS16892，659–669。 | [会议记录](https://papers.miccai.org/miccai-2026/1131-Paper1296.html) · [DOI](https://doi.org/10.1007/978-3-032-38233-7_62) | 会议页代码、数据均列N/A，未核实公开包 |
| R16 | Where It Moves, It Matters: Referring Surgical Instrument Segmentation via Motion，Meng Wei、Kun Yuan、Shi Li、Yue Zhou、Long Bai、Nassir Navab、Hongliang Ren、Hong Joo Lee、Tom Vercauteren、Nicolas Padoy。SurgRef，AAAI 2026。 | [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/38027) · [arXiv 2601.12224](https://arxiv.org/abs/2601.12224) | [SurgRef与Ref-IMotion入口](https://github.com/weimengmeng1999/SurgRef) |
| R17 | ReGround-Surg: Reliability-Guided Anchor Grounding for Referring Surgical Video Segmentation，Jiaxin Wen、Ming Yin、Lu Liu、Zeyu Fu。2026-08-25 v1，作者发布记录标注PRCV2026 Oral，出版卷页未独立核查。 | [arXiv 2608.24671](https://arxiv.org/abs/2608.24671) | [代码](https://github.com/JiaxinWen1/ReGround-Surg) |
| R18 | Mitigating Query Selection Bias in Referring Video Object Segmentation，Dingwei Zhang、Dong Zhang、Jinhui Tang。TQF，ACM MM2025，3952–3961。 | [ACM DOI](https://doi.org/10.1145/3746027.3755256) · [arXiv](https://arxiv.org/abs/2509.13722) | [TQF](https://github.com/DavidZhang-1025/TQF) |
| R19 | UniSurgSAM: A Unified Promptable Model for Reliable Surgical Video Segmentation，Haofeng Liu、Ziyue Wang、Alex Y. W. Kong、Guanyi Qin、Yunqiu Xu、Chang Han Low、Mingqi Gao、Lap Yan Lennon Chan、Yueming Jin。2026-04-04预印本，ReSurgSAM2扩展工作。 | [arXiv 2604.03645](https://arxiv.org/abs/2604.03645) | [项目](https://jinlab-imvr.github.io/UniSurgSAM/) |
| R20 | OnlineRefer: A Simple Online Baseline for Referring Video Object Segmentation，Wu等。ICCV2023。 | [CVF](https://openaccess.thecvf.com/content/ICCV2023/html/Wu_OnlineRefer_A_Simple_Online_Baseline_for_Referring_Video_Object_Segmentation_ICCV_2023_paper.html) | 以原文作者入口为准 |
| R21 | LD-RSVIS: A Large-Scale and Diverse Benchmark for Referring Surgical Video Instrument Segmentation，2026-09预印本，基线Cascade-RSVIS。完整作者本次未逐项复核。 | [arXiv 2609.23067](https://arxiv.org/abs/2609.23067) | [作者团队仓](https://github.com/VAIL-Fan/LD-RSVIS) · [首作者仓](https://github.com/zanwang01/LD-RSVIS) |

## 二次反查的近邻

| 编号 | 题名、作者与状态 | 证据入口 |
|---|---|---|
| R22 | SPACE: Sparse Predictive Attractor via Counterfactual Eviction for Streaming Video Memory，Hongjin Niu、Weizhan Zhang、Shuo Bao、Jiahao Wang、Muyan Jiao、Kairui Wen、Yong-Jin Liu。2026-09-26 v1，预印本。 | [方法与附录](https://arxiv.org/html/2609.32592v1) · [作者仓库](https://github.com/GilliaN-HJ/SPACE) |
| R23 | Evidence-Driven Failure Diagnosis and Recovery for Video Object Segmentation，Valay Bundele、Susmit Agrawal、Mehran Hosseinzadeh、Hendrik P. A. Lensch。VIGIL，2026-11-28 v1，预印本。与R15为不同论文。 | [原文](https://arxiv.org/html/2611.38601v1) · [作者项目](https://valaybundele.github.io/VIGIL) |
| R24 | From Faulty Memories to Corrected Actions: Dependency-Guided Rollback Repair for Memory-Augmented Agents，Caili Yu、Yiqi Wang、Jiaqi Zhang、Yiqun Duan、Mingkai Zheng、Zhangkai Wu、Kaize Shi、Taotao Cai。2026-08-11 v1，预印本。 | [原文](https://arxiv.org/html/2608.10502v1) |
| R25 | Robust Promptable Video Object Segmentation，Sohyun Lee、Yeho Gwon、Lukas Hoyer、Konrad Schindler、Christos Sakaridis、Suha Kwak。MoGA，arXiv备注Accepted to CVPR2026，2026-09-29 v2。 | [版本与接收备注](https://arxiv.org/abs/2605.12006) |

## 数据集与实际访问记录

| 编号 | 资源 | 原始入口与核查边界 |
|---|---|---|
| D01 | Ref-EndoVis17精修标注 | [HF发布包](https://huggingface.co/datasets/HeverLaw/Ref-EndoVis17)，本次完整读取标注ZIP并解析valid索引PNG。 |
| D02 | Ref-EndoVis18精修标注 | [HF发布包](https://huggingface.co/datasets/HeverLaw/Ref-EndoVis18)，本次完整读取标注ZIP并解析valid索引PNG。 |
| D03 | EndoVis2017 | [挑战下载入口](https://endovissub2017-roboticinstrumentsegmentation.grand-challenge.org/Data/) · [挑战论文](https://arxiv.org/abs/1902.06426)，匿名访问本轮403，需要按原站流程获取RGB。 |
| D04 | EndoVis2018 | [挑战下载入口](https://endovissub2018-roboticscenesegmentation.grand-challenge.org/Data/) · [挑战论文](https://arxiv.org/abs/2001.11190)，匿名访问本轮403。 |
| D05 | EndoVis-RS/RSVIS | [作者仓库及申请说明](https://github.com/whq-xxh/RSVIS)，与精修Ref版协议不同。 |
| D06 | iSurg与旧版SA-SV | [R13及仓库](https://github.com/jinlab-imvr/SurgSLOT)，分源获取，院内四段长视频未视为公开已获数据。 |
| D07 | SurgSLOT demo | [公开HF入口](https://huggingface.co/datasets/HeverLaw/SurgSLOT-demo)，本次Range读取ZIP中央目录证实两条RGB/mask序列，尚未做完整跨包像素叠加。 |
| D08 | Ref-IMotion | [R16作者仓库](https://github.com/weimengmeng1999/SurgRef)，完整包、模型权重和使用许可链尚未核实齐全。 |
| D09 | PhaKIR | [Zenodo受限记录](https://zenodo.org/records/15740620) · [数据论文DOI](https://doi.org/10.1016/j.dib.2026.113147) · [标注定义](https://arxiv.org/html/2511.06549v1)，未提交申请。 |
| D10 | LD-RSVIS | [R21论文及仓](https://github.com/VAIL-Fan/LD-RSVIS)，本轮README coming soon，无可获取完整数据证明。 |
| D11 | UniPVOS | [UniSurgSAM项目](https://jinlab-imvr.github.io/UniSurgSAM/)，本轮未核实完整四源数据包。 |
| D12 | CholecSeg8k | [原始论文](https://arxiv.org/abs/2012.12453) · [原始Kaggle](https://www.kaggle.com/datasets/newslab/cholecseg8k)，语义短片不能直接等同长时实例跟踪数据。 |

## 固定代码证据

本次SAM3源码审查锁定提交 `31cb7e624e4fe95301b1be1d4e809111593d2e45`，提交日期2026-11-17。04中逐项给出构建器、文本融合、检测关联、空间/指针读取、写入和共享桶的函数位置，源码行号只对应该快照。权重受控访问、真实GPU推理及训练均未执行。[固定README](https://github.com/facebookresearch/sam3/blob/31cb7e624e4fe95301b1be1d4e809111593d2e45/README.md) · [模型构建器](https://github.com/facebookresearch/sam3/blob/31cb7e624e4fe95301b1be1d4e809111593d2e45/sam3/model_builder.py) · [许可证](https://github.com/facebookresearch/sam3/blob/31cb7e624e4fe95301b1be1d4e809111593d2e45/LICENSE)

### 末轮补齐的元数据与近邻

- R06作者为Junbao Zhou、Ziqi Pang、Yu-Xiong Wang，已从CVF citation_author元数据核实。
- R08作者为Wanyun Li、Jack Fan、Pinxue Guo、Lingyi Hong、Wei Zhang，IEEE TCSVT 34(10)，10208–10222，2024，DOI为10.1109/TCSVT.2024.3404469。上表的作者/卷期待核项在此补齐。[DBLP出版记录](https://dblp.uni-trier.de/rec/journals/tcsv/LiFGHZ24.html)
- R09作者为Shengye Qiao、Changqun Xia、Yanjie Liang、Xiaowu Chen、Jia Li，IEEE TPAMI48(9)，10266–10283，2026-09，DOI为10.1109/TPAMI.2026.3684742。上表的元数据待核项在此补齐。[期刊索引](https://pubmed.ncbi.nlm.nih.gov/41989908/)
- R13 v2作者为Haofeng Liu、Ziyue Wang、Sudhanshu Mishra、Mingqi Gao、Guanyi Qin、Chang Han Low、Alex Y. W. Kong、Zhu Zhuo、Huazhu Fu、Joseph S. Ng、Yueming Jin。v1提交日确认为2025-11-20。[版本记录](https://arxiv.org/abs/2511.16618)
- R21作者为Zan Wang、Yunhe Feng、Dong Nie、Oluwatosin Oluwadare、Kewei Sha、Yan Huang、Heng Fan，v1为2026-09-19。[原始记录](https://arxiv.org/abs/2609.23067)
- R26为Tracking over a Thousand Objects with Frozen SAM，Kaining Ying、Henghui Ding，方法称SAM1K，2026-12-01 v1预印本。冻结SAM2.1/3，使用局部窗口、共享背景记忆和satellite tokens。它进一步压缩P4通用预算分配的创新空间。千目标实验指标不能外推到少数手术器械。本轮重试后已核实摘要和作者，主审查未全面复现其代码。[原始记录与代码入口](https://arxiv.org/abs/2612.01656)

末轮少数请求曾连接失败，随后已恢复上述原始记录核查。未完成的全文/代码复现依然在对应报告标明。
