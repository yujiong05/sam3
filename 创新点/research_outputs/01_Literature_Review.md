# 01　长时序手术视频文本引导分割文献综述

检索截点为 2026-12-07。决定技术路线时，最有区分力的证据来自三组对照。ReGround-Surg 报告单改初始定位就能提高全视频指标。ReMeDI 在提供真实初现掩膜后仍通过控制记忆获得提升。SurgRef 在同一视觉视频上更换表达方式，模型表现明显变化。三者分别指向初始定位、身份传播、语言依赖，实验设计应逐一定位瓶颈。[ReGround-Surg 表8](https://arxiv.org/html/2608.24671v1) · [ReMeDI 表1、4](https://papers.miccai.org/miccai-2026/paper/5016_paper.pdf) · [SurgRef 表4](https://arxiv.org/html/2601.12224v1)

## 1　如何检索，如何解读证据

本报告是定向范围综述。以 arXiv、会议开放论文集、期刊索引和作者仓库交叉验证；会议版优先用于数字，作者最新版用于版本变更。先按 SAM、RVOS、长视频记忆和 surgical instrument segmentation 广搜，再按 memory eviction、occlusion、re-identification、query selection bias、surgical grounding 精检。随后逐项检索点名方法及其近邻，沿 ReSurgSAM2→UniSurgSAM、SAM2S→SurgSLOT、ReMeDI→VIGIL 追到扩展或同组后续，沿 SurgSLOT 和 VIGIL 的基线回溯 DAM4SAM、XMem 等；最终以 counterfactual eviction、selective rollback、failure diagnosis、causal streaming 等机制词逆向复查。第 05 份报告列出每个候选的反例。此过程没有构建穷尽性引文图或系统评价的去重计数。

下表的“作者”表示原文明确讨论；“表证”表示可直接由指定表格观察；“推断”表示本综述据此提出的适用边界。“未核实”表示保留空白。J&F 为区域 Jaccard 与边界 F 的均值，分值按论文的百分制记录。“提升 3 点”指绝对分差。原文 FPS 均依赖硬件、对象数和评估实现。训练数据如为多阶段复杂配方，下文只列与解释实验相关的来源。

## 2　逐篇对照

完整标题、作者、正式发表状态、预印本修订记录和代码集中在 [07 参考文献](07_References.md)。各行的结果属于本行评估协议。

### 2.1　视觉提示传播、记忆读写与基础模型

|论文、基础模型|问题与机制变化|训练、测试及结果|局限、可借鉴点与证据|
|---|---|---|---|
|STCN，NeurIPS 2021，自建对应网络|各对象共享图像间对应关系，用负平方欧氏距离替代内积，改善少数键主导全部读取的问题。|静态图像模拟与视频训练；评估 DAVIS、YouTube-VOS，作者报告多对象超过 20 FPS。|推断：首帧真实掩膜已给定，没有语言指代验证；可借用“读权重是否集中”诊断，不可据权重直接断言某条记忆造成错误。[原文 §3–4](https://arxiv.org/abs/2106.05210) · [代码](https://github.com/hkchengrex/STCN)|
|XMem，ECCV 2022，自建 VOS|感知、工作、长期三级记忆；按使用统计把工作记忆固化为长期原型。|视频训练含 DAVIS、YouTube-VOS；Long-time Video 表1，原速设置 J&F 89.8±0.2，表中 3× 设置 90.0±0.4。|作者 §4.4 指出极快运动和严重模糊仍会失败；固定长期原型或分层本身已成熟。3× 为该论文专用压力协议。[表1、§4.4](https://arxiv.org/abs/2207.07115) · [代码](https://github.com/hkchengrex/XMem)|
|RMem，CVPR 2024，AOT/DeAOT|限制槽位，使用时间位置编码，结合读取相关性与新鲜度的 UCB 式淘汰。|VOST、Long Videos 等；后者表2，同文重跑 DeAOT 89.4→91.5 J&F；VOST 表3报告困难末段 J。|表证：图4中容量增加并不单调改善结果；Long Videos 部分只有三条长验证视频。应设同预算及 FIFO/随机/固定间隔对照。[表2–4、图4](https://openaccess.thecvf.com/content/CVPR2024/html/Zhou_RMem_Restricted_Memory_Banks_Improve_Video_Object_Segmentation_CVPR_2024_paper.html) · [项目](https://restricted-memory.github.io/)|
|HFVOS，IEEE TCSVT 2024，自建 VOS|缓冲记忆综合历史与后续线索；双流选择网络进行选择与丢弃，并以渐进选择损失训练。|DAVIS17 val 86.8 J&F / 33.0 FPS，LVOS val 58.0 / 37.4 FPS；逐阶段训练配方未独立核实。|推断：须确定“未来”是相对待选择记忆还是相对当前输出，复现应记录决策延迟。公开摘要可证机制和指标，完整消融数值未核实。[期刊](https://ieeexplore.ieee.org/document/10538289/) · [代码](https://github.com/L599wy/HFVOS)|
|CSNet，IEEE TPAMI 2026，Change-Sensitive Network|检测目标语义与空间变化以决定何时更新；片段内保留原型，跨片段放大变化，决定怎样更新。|作者报告八个常规、复杂和长视频评估集。此轮取得期刊索引和摘要，逐集结果、训练配方及公开代码未核实。|推断：用变化点决定写入已有直接先例；不能据该文推断表达条件下的具体实例身份恢复能力。[期刊记录、摘要](https://pubmed.ncbi.nlm.nih.gov/41989908/)|
|SAM 2，ICLR 2025，SAM 2.1 为官方另发权重|视觉提示、流式记忆注意力与掩膜传播，支持追加交互；产生对象指针和掩膜条件特征。|SA-1B、SA-V 等训练，通用视频分割评估；原文跨领域交互实验报告达到既有方法相当质量所需交互次数少于其三分之一。|作者讨论遮挡、相似物体及快速运动的困难；视觉提示可分离传播误差，纯文本轨道需增加 grounding。[论文](https://arxiv.org/abs/2408.00714) · [实现](https://github.com/facebookresearch/sam2)|
|SAM2Long，ICCV 2025，冻结 SAM 2|每帧保留多个高累积分支，按不确定性分叉；视频结束后选择整段最优路径。|免训练；SA-V、LVOS 等，四种模型规格等 24 项配对结果平均 +3.0 J&F，最高 +5.3 点。|作者指出上限受冻结模型约束，主要设计针对单目标。最终整段择优使用后续帧，与逐帧不可撤销输出应分轨。[表1、局限段](https://openaccess.thecvf.com/content/ICCV2025/papers/Ding_SAM2Long_Enhancing_SAM_2_for_Long_Video_Segmentation_with_a_ICCV_2025_paper.pdf) · [代码](https://github.com/Mark12Ding/SAM2Long)|
|SAM 3，ICLR 2026；SAM 3.1，2026-03 官方更新|概念分割用短名词短语或示例穷举相应实例；共享感知编码的 detector 与记忆 tracker 协作。3.1 Object Multiplex 联合处理多对象并共享记忆。|SAM 3 训练含 SA-Co 数据，评估 SA-Co 与视觉提示基准；官方 3.1 模型卡报告 H100、128 个对象时推理约快 7 倍，六项外加一项共七个 VOS 基准中六项改善。|推断：穷举同名实例与“按关系唯一指认一个实例”任务定义不同；128 对象速度不能外推到单器械或低显存卡。[论文与版本](https://arxiv.org/abs/2511.16719) · [3.1 模型卡](https://huggingface.co/facebook/sam3.1) · [代码](https://github.com/facebookresearch/sam3)|

### 2.2　手术视频与自然语言指代

|论文、基础模型|问题与机制变化|训练、测试及结果|局限、可借鉴点与证据|
|---|---|---|---|
|ReSurgSAM2，MICCAI 2025，SAM2 系|跨模态时空 Mamba 辅助定位；可信初始帧选择 CIFS 启动跟踪，多样性驱动长期记忆 DLM。|Ref-EndoVis17 器械 / 18 器械 / 18 组织分别为 77.73 / 80.62 / 75.09 J&F。EV17 表4，默认 74.70，增加近期容量 74.68，定间隔 75.32，DLM 77.73。|表证：改锚帧和改传播均能提升终点；用同一锚帧分离两者。作者将其列为在线，实际启动窗口须与无延迟输出分开。[表2–4](https://papers.miccai.org/miccai-2025/paper/0617_paper.pdf) · [代码与数据](https://github.com/jinlab-imvr/ReSurgSAM2)|
|ReGround-Surg，PRCV 2026 作者标注 Oral，基于 ReSurgSAM2|文本条件空间可靠度图同时门控侧适配器、重加权视觉至文本注意力；改善跟踪前锚点。|同名三划分 81.50 / 83.71 / 76.03。EV18 器械表8，锚帧 J&F 62.90→72.42，最终 80.62→83.71；表3仅侧适配器 82.43，仅重加权 81.22。|表证：约 9.5 点初始锚帧改进只对应约 3.1 点最终增益；不能用这些数字推导长期换 ID 已解决。[表2、3、8](https://arxiv.org/html/2608.24671v1) · [代码](https://github.com/JiaxinWen1/ReGround-Surg)|
|SurgRef，AAAI 2026，LMPM 系 / Swin + 冻结 RoBERTa|按表达与运动相关性从序列选关键帧，使术语、位置、交互动作共同支持定位。|Ref-IMotion 的 EV-IM17 / EV-IM18 添加 KFS 后 J&F 为 89.42 / 84.48；去掉 KFS 为 87.70 / 80.27。表4用原表达训练，原表达测试 87.70，去位置测试 59.66。|表证：存在显著表达风格依赖；模型先给候选帧评分再选 top-k，严格在线变体需重新规定可见前缀。其 EV-IM17 与 Ref-EndoVis17 有不同标注与协议。[表2–4](https://arxiv.org/html/2601.12224v1) · [代码与数据](https://github.com/weimengmeng1999/SurgRef)|
|TQF，ACM MM 2025，Video-Swin / 查询式解码|拆解为外观、帧内关系和帧间运动查询；分别利用位置交互、轨迹对齐辅助选择目标。|自然视频 Ref-YouTube-VOS、Ref-DAVIS17、A2D、JHMDB、MeViS；MeViS val 表2，Tiny 50.1、Base 52.8 J&F。|推断：三种查询分工有直接先例；该结果不能证明可在动作结束后仍锁定手术实例。[表1–3](https://arxiv.org/abs/2509.13722) · [代码](https://github.com/DavidZhang-1025/TQF)|
|SurgSLOT / SAM2S，同一预印本的两个版本；SAM2、SAM3|用时序一致与视觉语言监督学习对象身份，再以同一表征选择可靠记忆；推理入口为首帧视觉提示。|iSurg 训练/跨集测试；v2 表2，SurgSLOT-SAM2 / SAM3 宏平均 81.0 / 82.8 J&F，比对应同域微调基线高 5.1 / 5.3 点。作者在四个长时子集分段分析。|表证：图中时间分段与独立恢复事件是不同统计单位；四段 30 分钟院内材料不能自动计入公开实验。训练时有语言监督不能等同测试时接受自然语言指代。[v2 §3、§5.2](https://arxiv.org/abs/2511.16618v2) · [代码](https://github.com/jinlab-imvr/SurgSLOT)|
|ReMeDI-SAM3，MICCAI 2026，冻结 SAM3|过滤冗余/不可靠写入，保留遮挡前状态；分段插值扩展有效记忆，特征重识别和时间投票纠正身份。|零样本 EndoVis17/18、CholecSeg8k。表1初现 GT mask，EV17 的 IoU 70.76→76.65、mcIoU 68.42→74.29；EV18 mcIoU 66.46→74.37。|表证：表2槽位 7/15/20 的 EV17 IoU 75.84/76.65/76.11；固定 GT 初现提示屏蔽了语言歧义，表1给的类别聚合指标也不是逐事件 ID switch。[表1–5](https://papers.miccai.org/miccai-2026/paper/5016_paper.pdf) · [代码](https://github.com/cgtuebingen/remedi-sam3)|
|VigilSAM3，MICCAI 2026，SAM3|像素、类别和帧三级记忆防护；因果调度器在 Trust/Correct/Reset 间选择，GRPO 训练。|Hepa-Vein 三类语义分割，DSAD 血管评估。表1，Hepa-Vein 三类 Dice 为 80.36 / 66.73 / 82.33，22.53 FPS；表3完整模型汇总 Dice 为 69.18，汇总口径与表1各类别应分开。|表证：表3与邻近段落的 M1、M2 描述不一致，算术核对见05；类别掩膜缺少实例身份监督，数据发表与能否下载也须区分。[会议原文表1–3](https://papers.miccai.org/miccai-2026/paper/1296_paper.pdf)|
|UniSurgSAM，2026 预印本，为 ReSurgSAM2 扩展；SAM2 系|分开优化定位、跟踪，加入存在性、边界感知长期跟踪、失败时回到定位阶段；输入支持视觉、文本、语音。|四个公开来源构建 Uni 系列；文本器械部件表4，Uni-EndoVis17 上 ReSurgSAM2 69.1、UniSurgSAM 77.7 J&F。|作者讨论跨术式泛化受训练术式限制、语音识别未针对手术室噪声。应把“检测失败后重定位”设为强对照。[§3–5、表3–4](https://arxiv.org/html/2604.03645v1) · [项目与代码](https://jinlab-imvr.github.io/UniSurgSAM/)|

### 2.3　逆向检索发现的近邻

|文献|已覆盖的机制和实验证据|对创新判断的影响|
|---|---|---|
|SPACE，2026 预印本|冻结多步 JEPA，在固定容量的历史集合上预测不同淘汰动作的后果；训练使用未来效用。Assembly101 表1，动作 mAP 为 0.1468，Reservoir 为 0.1466，效用及扰动恢复另行评估。|反事实未来效用本身已有直接先例。须区分动作预测和单实例像素身份风险。[§3.2、表1、12](https://arxiv.org/html/2609.32592v1)|
|VIGIL，2026 预印本，基于 SAM3 的通用 VOS|序贯失效检测、身份对比训练的 VLM、主动放大和有条件提交；SA-V 的失效检测率作者报告 86%，其四个基准的追踪效果及组件消融见表1–3。|“发现错了再确认并修正”已有直接竞争者。附录 B.2.5 的既有历史保留方式提供可检验的残余污染问题，不代表污染已经在手术数据证实。[方法、表1–3、附录](https://arxiv.org/html/2611.38601v1) · [项目](https://valaybundele.github.io/VIGIL)|
|Dependency-Guided Rollback Repair，2026 预印本，语言代理|基于依赖追溯、再验证、选择性重放修复代理记忆。受控任务表2去除回滚规划后恢复率 0.853→0.713。|“记忆依赖图+选择性回滚”已有跨域具体实现；实体是推理记录/工具结果。图像中连续的注意力权重如何映射为可干预影响仍待实证。[表2–4](https://arxiv.org/abs/2608.10502)|
|DAM4SAM，CVPR 2025，SAM2|分离干扰相关的历史和近期对象状态，让跟踪器记住易混对象出现的场景。|把负例或竞争对象写进记忆已有近邻；必须对照其简单同骨干策略。[CVPR 论文](https://openaccess.thecvf.com/content/CVPR2025/html/Videnovic_A_Distractor-Aware_Memory_for_Visual_Object_Tracking_with_SAM2_CVPR_2025_paper.html)|
|OnlineRefer，ICCV 2023；RobustPVOS/MoGA，2026|前者顺序传播查询以完成自然视频语言指代；后者研究可提示视频分割的扰动鲁棒性。|查询延续、扰动注入本身均有先例。只有表达时间作用域或扰动结束后的持续记忆污染构成单独可测的增量问题。[OnlineRefer](https://openaccess.thecvf.com/content/ICCV2023/html/Wu_OnlineRefer_A_Simple_Online_Baseline_for_Referring_Video_Object_Segmentation_ICCV_2023_paper.html) · [RobustPVOS](https://arxiv.org/abs/2605.12006)|

## 3　哪些结论能迁移到毕业设计

1. **先分清对象。** 类别文本命中、唯一实例选对、何时应输出空掩膜是三个不同的判断。可将“所有同名候选的最佳 IoU”“实际选中实例的 IoU”“同类竞争者错误率”并列，判断改进来自候选生成还是身份选择。以首帧 GT 初始化的 VOS 只能辅助回答传播问题。[SAM 3](https://arxiv.org/abs/2511.16719) · [ReMeDI](https://papers.miccai.org/miccai-2026/paper/5016_paper.pdf)
2. **先量化错误来源。** 文本锚点 Oracle、真实锚帧固定、跟踪后人工纠正三轨可区分初始化失败、恢复失败和纠错后复发。特别应在同一提示、同一视频和相同槽位数下与置信度、多样性以及全清空重启比较。[ReGround-Surg 表8](https://arxiv.org/html/2608.24671v1) · [VIGIL 附录](https://arxiv.org/html/2611.38601v1)
3. **选择与假设匹配的实验单位。** 跨术式、按视频进度五等分、真实离场后再次出现、去除位置词和构造烟雾等试验回答不同问题。用于跨视频结论的置信区间应以独立手术或视频为单位，恢复样本应报告可审核的事件数量；无身份标签的时刻留为空缺。[SurgSLOT §5.2](https://arxiv.org/abs/2511.16618v2) · [SurgRef 表4](https://arxiv.org/html/2601.12224v1)

对本科工作量而言，充分有据的起点是已有手术文本基准与冻结主干。是否存在值得写成论文的残余错误、跨查询不同的最优记忆动作或动作结束后的错换身份，均需在这些样本中验证。本文引用的任何已有指标均不是新方案的实测结果。

## 4　末轮新增近邻

2026-12-01的预印本Tracking over a Thousand Objects with Frozen SAM（Kaining Ying、Henghui Ding，SAM1K）已从原始记录核实。冻结SAM2.1/3，在局部窗口保留对象记忆块，共享背景并以少量satellite tokens访问窗口外记忆。该工作进一步降低P4通用记忆预算分配的新颖性评价。摘要中的千目标加速不能外推至少量手术器械，代码未在本机复现。[原始论文与项目入口](https://arxiv.org/abs/2612.01656)
