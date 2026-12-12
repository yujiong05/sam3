# 数据集、基线与可复现实验协议

核查日期为 2026-12-07。**具有可验证的文本—目标 ID—像素链路的首选数据是 ReSurgSAM2 精修版 Ref-EndoVis17/18。** 两份公开标注 ZIP 已完整取回并解码；与公开 SurgSLOT 演示视频重合的两条序列可供冒烟。正式对比仍需按原始数据条款取得其余 RGB。现有证据支持评估分钟尺度的在线分割、标签消失后恢复和局部同类竞争。连续半小时、自然语言、逐帧物理器械身份三者同时满足的公开测试集，此次未证实。

## 一、数据取得、规模、时间边界和标注

表中帧数指发布或论文定义的采样帧，每一行说明标签密度。“可申请”表示存在申请入口，审批结果和时限未知。本次只访问公开资源，没有替研究者提交申请或接受条款。

|数据与入口、使用权|视频、帧、时长、连续性和拆分|Mask、ID、文本、缺失/重现证据|适用监督与边界|
|---|---|---|---|
|Ref-EndoVis17 精修版。作者 HF 标注包 18,293,039 B，卡片 CC BY-NC 3.0。RGB 单独向挑战申请；本机匿名访问挑战 Data 页返回 HTTP 403。 [标注](https://huggingface.co/datasets/HeverLaw/Ref-EndoVis17) · [RGB](https://endovissub2017-roboticinstrumentsegmentation.grand-challenge.org/Data/) · [原作者整理脚本](https://github.com/jinlab-imvr/ReSurgSAM2/tree/main/datasets)|实读 10 序列，各 300 采样帧；7 train/3 valid，2,100/900 张主掩膜。valid 为 seq_2、5、6；同源 iSurg EV17 表中 1 Hz、每段约 300 s。按序推理于发布采样网格，无法还原秒内动作。|每个采样帧有索引 PNG；valid 全序列表达映射 obj_id，train 含帧属性。seq_2 与 seq_6 均确有同类不同 ID。空缺后标签重现数见下表。|可评像素损失、ID 候选排序、标签重现后 J。观察到同 ID 不等于验证器械离体之后仍为同一物理工具。|
|Ref-EndoVis18 精修版。作者 HF 标注包 25,098,848 B；使用以数据卡及原片条款为准。 [标注](https://huggingface.co/datasets/HeverLaw/Ref-EndoVis18) · [原片入口](https://endovissub2018-roboticscenesegmentation.grand-challenge.org/Data/) · [组织说明](https://github.com/jinlab-imvr/ReSurgSAM2/blob/main/datasets/README.md)|实读 15 序列，各 149 帧；11 train/4 valid，1,639/596 张主掩膜，valid 为 seq_2、5、9、15。同源 iSurg EV18 报告 1 Hz、约 149 s。匿名访问原片 Data 页亦为 403。|valid 中共 22 个表达—ID 对，含组织；seq_2 同时有器械动作短语和纯组织名。每张采样帧有调色板标签。|可做固定表达全程和空窗评测。组织目标单列；不把组织标签当器械 ID。|
|原始 EndoVis17/18 和 EndoVis-RS17/18。RSVIS 作者要求通过 Google 邮箱申请 Google Drive。 [RSVIS 说明](https://github.com/whq-xxh/RSVIS) · [17 挑战论文](https://arxiv.org/abs/1902.06426) · [18 挑战论文](https://arxiv.org/abs/2001.11190)|挑战版与 RS/Ref 版分别取样、划分。LD-RSVIS 表1汇总 RS 为32段、约4.8k帧、均长150帧；实际秒数、当前 RS 压缩包和重现事件未实测。|原挑战供器械/部件/类型或场景语义等标签，本身不提供上述全序列自然语言指代。RSVIS 根据目标可见帧提供文本，和 ReSurgSAM2 首次出现构造的全程指代协议不同。|能复现原任务时单独成表；禁止串接短片或把类别色值直接解释为终身实例身份。|
|Ref-IMotion，来自 SurgRef。仓库可访问，检索主分支无发布的整套 meta_expressions/掩膜包，作者写明 GraSP 将在扩展版后发布，预训练模型待放出。缺完整获取链和统一再使用许可。 [论文及表1–2](https://ojs.aaai.org/index.php/AAAI/article/download/38027/41989) · [代码](https://github.com/weimengmeng1999/SurgRef)|319 个短片，21,350 帧，平均约 67 采样帧；源为 EndoVis17/18、CholecSeg8k、GraSP，分源帧率和片段实际秒数未从标注包核实。三个子集各自训练和测试，CholecSeg8k-IM 为从 GraSP-IM 训练后零样本测试。|718 条表达（360 静态属性、358 运动），论文提供实例掩膜、时间范围，部分用进入/离开动作。同一物理实例跨独立短片无已核实对应；不能据文字统计反推遮挡次数。|适合短片运动文本与作用时间诊断；只有交付的图像、标签、时间窗和许可均具备时才能作为外测，复杂文本专项不应成为核心可行性的前提。|
|iSurg / 旧版 SA-SV。现仓要求按来源获取，不重新分发全库，含院内数据。Demo 许可 CC BY-NC-ND 4.0，仍须遵循原 EndoVis 条款。 [现论文 §3 及表1](https://arxiv.org/html/2511.16618v2) · [旧版](https://arxiv.org/abs/2511.16618v1) · [官方收发说明](https://github.com/jinlab-imvr/SurgSLOT) · [demo 下载](https://huggingface.co/datasets/HeverLaw/SurgSLOT-demo)|新版项目页 735 段、约176k帧、2.45k masklets、六类手术；15个公开来源及1个院内来源；按数据源跨域测试。NUH-Hyst 4段，各约30 min、1 Hz，不能作为已获取的公开核心测试。旧版 SA-SV 报约61k帧、1.6k masklets，不能混用。|由既有标签重整或传播审核得到 masklet，存在同类实例分离标准；不保证每一帧为独立人工描边。原实验首帧视觉提示，类别名称可用于训练，缺少完整原生实例指代表达。|按原假设做相同视觉提示的长期记忆测试；如用类别模板，单列“构造查询”，仅在可唯一确定目标时计算实例文本指标。|
|PhaKIR。Zenodo API 的 access_right=restricted, license=cc-by-nc-sa-4.0；注册并提交研究目的后由作者审核。 [Zenodo](https://zenodo.org/records/15740620) · [数据论文](https://doi.org/10.1016/j.dib.2026.113147) · [标注定义](https://arxiv.org/html/2511.06549v1)|8台胆囊切除术，3中心，总323 min 55 s，各约28–57 min；25 fps 共485,875帧，1 Hz 掩膜和关键点共19,435帧。去隐私剪切点有 Cuts.csv，遇剪切应重置或分层处理。八段均为挑战训练数据，独立挑战测试集未公开。建议按手术留一或按中心留一，披露非官方划分。|掩膜 R/G 编类别，B 区分同类实例，只标可见部分；未查到对换器械、出入画、剪切前后物理 ID 的保证，无原生指代文本。存在空掩膜不能直接归因为遮挡。|可用 25 fps 作输入、只对有 GT 的 1 Hz 计分；或全方法均以 1 Hz 输入。模板语言与少量人工事件核查是新增标注，不能宣称原生长时 RVOS。在获批前作为可选迁移数据。|
|LD-RSVIS，Cascade-RSVIS。作者团队仓 README 实查为 coming soon，首作者仓仅标题，HF 精确名称搜索无匹配；未取得许可、RGB、实例清单或掩膜。 [正文 §3/表1–2](https://arxiv.org/html/2609.23067v1) · [团队仓](https://github.com/VAIL-Fan/LD-RSVIS) · [首作者仓](https://github.com/zanwang01/LD-RSVIS)|3,536 段；2,853 train/683 test，880,080/207,282 帧；原术视频采代表性短片，同一源视频不跨拆分。平均约308帧，不能将1.09M帧理解为单段手术长程。分段秒数未核。|论文报告 58,666 条表达，30种器械、25种手术，单/多/无目标，逐帧空间标注；无目标表达描述的是整段无所指，与同一目标中途消失不同。未核实物理再入标签。|适合将来同协议检验存在性/多目标集合；目前以论文作强方法参考，不依赖此集训练或复现数值。|
|UniPVOS / UniSurgSAM。项目页、论文可访问；本轮未核实同时可下载四源 RGB、文本和 masklet 的完整包及其许可证。 [项目](https://jinlab-imvr.github.io/UniSurgSAM/) · [论文表1–3](https://arxiv.org/abs/2604.03645)|在 EndoVis17、18、RARP50、SurgAI3.8k 上重构；LD-RSVIS 表1汇总130段约25k帧。原论文 Uni-RARP50 训练44段13,043帧，测试10段3,252帧，合计54段16,295帧，训练与测试子集均长不能混用。|整器械与部件、组织 masklet，可用真实文本/音频或视觉提示；文本实行一次全局表达。重叠源需核对拆分。|适合条件性复现文本和视觉两栏，特别是 detector–tracker 自适应切换；不能以公开项目页替代文件获取证明。|

## 二、对已发布文件的检查与可启动规模

按 split/Annotations/<seq>/<frame>.png 与 valid/meta_expressions.json 的 exp → obj_id 对齐，将索引 PNG 在调色板模式读为整数图。训练包有分帧 location/action/unique 等属性，不能假设和 valid 一样自带固定英文句。Ref17 两包总量中并无 RGB；Ref18 亦由组织脚本外配原始 RGB。官方说明修正过 Ref17 seq_9、Ref18 seq_13 训练标签，复现需保存文件摘要。[文件布局和更正](https://github.com/jinlab-imvr/ReSurgSAM2/blob/main/datasets/README.md)

|数据 valid 与序列|发布表达数|有两侧出现的内部空缺段 ≥1 / ≥5 个采样点|最长连续缺失采样数|
|---|---:|---:|---:|
|17 seq_2 / seq_5 / seq_6|3 / 3 / 4|4 / 2；19 / 4；12 / 1|21 / 23 / 5|
|18 seq_2 / seq_5 / seq_9 / seq_15|7 / 6 / 4 / 5|11 / 3；15 / 5；9 / 2；3 / 2|60 / 94 / 14 / 6|

上表是**本次对两包 valid 全部1,496张主掩膜的计算**，未运行模型。对每条表达 ID 收集包含该 ID 任一像素的帧索引，取连续可见索引对 (a,b)，当 b−a>1 时空缺长度为 b−a−1。包含器械与所指组织，排除片头片尾；不加最小面积阈值，极小可见碎片会改变计数。累计17为35段（7段≥5），18为38段（12段≥5）。缺口计数只能证明标签缺失与重现，不能区分遮挡、出画、漏标、换器械。做 ReID 结论须在 RGB 上审阅并排除歧义，而不同阈值、器械子集要重算分母。[17 标注](https://huggingface.co/datasets/HeverLaw/Ref-EndoVis17) · [18 标注](https://huggingface.co/datasets/HeverLaw/Ref-EndoVis18)

**同类身份的实证。** Ref17 valid seq_2 两条 prograsp forceps（ID 1/2，初始表达区分左右和动作）在 260/300 帧均有非零像素。seq_6 两把 large needle driver（ID 4/5，左右）共同出现 163/300 帧。这是两台序列上的反例对，不是 423 个独立切换或重入事件。公开演示对应另外的 seq_5，及 Ref18 seq_2；两者的发布查询不能提供上述两对同类器械。比较同类竞争须获得相应 RGB，并在训练部分独立查找同类对。单从 uniq=False 或类别名无法判定器械已交换身份。[Ref17](https://huggingface.co/datasets/HeverLaw/Ref-EndoVis17)

**最小公开数据通路。** 本次对 591,625,380 B 的 SurgSLOT demo ZIP 发匿名 Range 请求，服务返回 206，从中央目录核实其中只有 EV17 seq_5（300 RGB、300 masks、3个 VOS 初始化文件）和 EV18 seq_2（149 RGB、149 masks、3个初始化文件）。两条序列均在 Ref 对应 valid 中。Ref18 seq_2 的 00000.png 实解为 1280×1024、索引含 0/1/2/3/7/11/13/14；发表达包括 ID1 的 bipolar forceps 和 ID2 的 prograsp forceps，各有限定动作。RGB 和 Ref 标注跨包运行前，应检查裁边、文件名、尺寸和轮廓叠加；此处未运行完整图像叠加或 SAM3 模型。以两条演示作调试后，应披露其用途，将相应结果列为探索性。两条都在官方 valid，绝不能用它们拟合参数再报整个 valid 的盲测。正式结果需要训练集 RGB 及更多独立序列，未取得原片时只能声称公开样例演示。[Demo](https://huggingface.co/datasets/HeverLaw/SurgSLOT-demo) · [两套数据布局](https://github.com/jinlab-imvr/SurgSLOT)

## 三、同骨干基线与评价协议

|比较组|输入、顺序和资源|可以回答的问题|
|---|---|---|
|原生 SAM3 PCS；固定 SAM3 + 最近 K / 均匀 / 置信门 / 多样性 / 近期邻域全重算 / 新方法|同一 commit、权重哈希、语言输入及目标选择规则；多实例原生输出先声明如何选所指轨迹，不能用 GT 挑 mask。所有方法统一 K、每帧读写字节/重算次数、精度、分辨率、采样率、批量和硬件。|机制归因；同时报告原生配置未经预算修改的完整结果。新方法的额外辅助监督、GPU 时间、缓存与参数单列。|
|ReSurgSAM2 / ReGround-Surg / UniSurgSAM；SurgRef 与 Cascade-RSVIS|仅在同一文本、划分、GT、在线/离线模式下比较；ReSurgSAM2 首次出现表达和可靠起始选择，ReGround-Surg 给锚帧评分，UniSurgSAM 一次全局表达，SurgRef 使用窗口运动线索。复现原生协议另列文献值；预看窗口必须标出。|端到端指代质量；不能从不同论文分数推出同骨干增益。运动表达和静态查询分栏。 [ReSurgSAM2](https://papers.miccai.org/miccai-2025/0774-Paper0617.html) · [ReGround-Surg](https://arxiv.org/abs/2608.24671) · [UniSurgSAM](https://arxiv.org/abs/2604.03645) · [SurgRef](https://ojs.aaai.org/index.php/AAAI/article/view/38027) · [Cascade-RSVIS](https://arxiv.org/abs/2609.23067)|
|XMem / SAM2Long / SurgSLOT；近期 ReMeDI-SAM3 / VigilSAM3 及 CSNet 以原协议复核可执行项|首帧 GT 掩膜/框/点的传播仅与同样提示的方法比较。也可用冻结的同一文本定位器为所有传播器发同一预测初始掩膜；分别公开定位成功率和端到端全样本结果。重检测、未来帧纠错、分支数及额外算力保持等价。|测记忆、修复、时序稳定性。GT 初始化指标用作传播诊断；不能占据文本端到端排行榜。 [XMem](https://github.com/hkchengrex/XMem) · [SAM2Long](https://github.com/Mark12Ding/SAM2Long) · [SurgSLOT](https://github.com/jinlab-imvr/SurgSLOT)|

1. **评价单位。** 每查询逐帧计算区域 J 与边界 F，先按查询、序列宏平均；分别列全帧、GT 可见帧和缺失帧误报率，固定双方皆空时的计分规则。器械与组织分栏。双目标使用一对一匹配并保持预测轨迹 ID，不逐帧用真值重选最佳候选。输出一个二值 mask 的方法不能直接宣称得到完整 MOT IDSW；可在可核验同类干扰物上报告预测与错误 ID 交并比更高的帧比例、首次错误后持续长度。
2. **恢复与污染。** 用上述 gap 定义，另分 1–4、5–14、≥15 个采样点，发布每组序列/事件数。回归后第1/3/5帧 J 以及至首个 J≥0.5 的帧数；到窗口末未恢复列为删失/失败。自然错误、人工替换同类/邻近 mask、背景污染分别报告；合成污染的 GT 注入仅在离线压力测试。跨帧 ID 有歧义标未知，若有效事件过少，只做案例/区间，取消总体身份结论。
3. **强制时间规则。** 因果轨只用当前及过去帧；固定滞后轨可修订 W 帧内预测，明示最坏显示延迟，提供相同 W 的重跑对照。全视频双向传播单开离线轨。时间自第一提示算起，不靠 GT 重启；报告首次获取目标耗时、对尚未出现目标的假阳性、预测丢失后的恢复。
4. **资源与统计。** 在同一机器记录解码/预处理、模型前向、修复重放与 CPU 卸载是否计时；固定预热，报告端到端 FPS、P50/P95 延迟、CUDA 峰值 allocated/reserved、CPU RAM、每帧候选/重算数、持久状态字节。分别给等精度与等预算曲线。按视频配对报告差值、逐视频结果及区间；测试视频很少时逐台列出，不用数百帧制造独立样本量。训练阶段按源手术划分，冻结阈值前不看最终验证轨迹；不使用相同 EndoVis 源在另一套派生数据训练后宣称零样本。
5. **候选适配。** P1 用错误重现率及等延迟全窗口重算，P2 用同类真值对与边际选择、最近邻/贪心竞争基线，P3 用动作/位置发生改变且同一标注 ID 可核验的片段与名词专用基线，P4 用等总存储字节/带宽的稠密特征与对象指针分配，P5 用同等标签预算比较置信门与扰动鲁棒写入，P6 用去掉文本、可信度或层级检索后的简单门控对照。只有独立序列上效益与代价达到预登记标准才保留相应主张。

## SAM 3 与 SAM 3.1 的版本、数据流及可修改性核查

核查日为 2026-12-07。已下载 Meta 官方仓库，逐函数核对 `31cb7e624e4fe95301b1be1d4e809111593d2e45`（提交于 2026-11-17）。以下行号均对应该快照。未下载受控权重、未在手术数据上实际运行模型。本节的可修改性结论来自代码审查，显存和准确率均须上机复测。[固定版本源码](https://github.com/facebookresearch/sam3/blob/31cb7e624e4fe95301b1be1d4e809111593d2e45/README.md)

### 选定版本与任务边界

Nicolas Carion 等的 *SAM 3: Segment Anything with Concepts* 发表在 ICLR 2026。arXiv v1 为 2025-11-20，v2 为 2026-03-28。Meta 于 2026-03-27 发布 SAM 3.1，更新写入同一论文附录 H。查询到的官方构建器显式提供 `version="sam3"` 和 `version="sam3.1"`，统一入口默认后者。3.0 为 848M 参数的检测、追踪共享视觉主干模型。3.1 引入每桶默认 16 个对象的共享记忆以及新的检查点。更大对象数下的速度优势并不能直接外推到少量手术器械。官方发布表中，3.0→3.1 在 YT-Temporal-1B 的文本 PCS cgF1 由 50.8 到 52.9，在 LVVIS 的 mAP 由 36.3 到 34.3；目标域/任务需要分别评测。[同行评议版本](https://openreview.net/pdf?id=r35clVtGzw) · [论文版本](https://arxiv.org/abs/2511.16719) · [3.1 发布表](https://github.com/facebookresearch/sam3/blob/31cb7e624e4fe95301b1be1d4e809111593d2e45/RELEASE_SAM3p1.md) · [版本路由](https://github.com/facebookresearch/sam3/blob/31cb7e624e4fe95301b1be1d4e809111593d2e45/sam3/model_builder.py#L1246-L1321)

原生文本 PCS 返回**所有**符合短名词短语的实例及各自 ID。论文附录 B 明示细颗粒医学术语、较长指代表达以及多属性查询的局限。对同类两把夹钳，输入器械类词只能生成候选；主任务必须规定模型如何仅用文本和当前/过去观测选择一条轨迹、如何输出空目标。复现方法包括单独评测原句的原生输出、预先固定的名词提取器加候选选择、GT 目标初始化的纯跟踪诊断；三者须分表。原文附录 B 关于逐物体独立处理的结论针对 3.0；3.1 应读附录 H。[任务定义与附录 B、C、H](https://arxiv.org/html/2511.16719v2)

### 从文本输入到可见 mask

| 步骤 | 固定代码与可观察行为 | 对改进的直接含义 |
|---|---|---|
| 会话与文本 | `start_session(resource_path)` → `add_prompt(frame_index,text)` → `handle_stream_request(type="propagate_in_video", propagation_direction="forward")` → `close_session`。3.0 概念提示分支会先 `reset_state`，再写入 `find_text_batch[0]`。引擎默认传播方向为 `both`。[公共 API](https://github.com/facebookresearch/sam3/blob/31cb7e624e4fe95301b1be1d4e809111593d2e45/sam3/model/sam3_base_predictor.py#L54-L151) · [文本状态](https://github.com/facebookresearch/sam3/blob/31cb7e624e4fe95301b1be1d4e809111593d2e45/sam3/model/sam3_video_inference.py#L840-L910) | 同一会话重复输入概念文本会重置相关状态。多查询条件对比应共享只读帧特征并独立维护状态，或明确定制输入过程。 |
| 文本视觉融合 | 外层按文本元组缓存 `detector.backbone.forward_text` 的结果。检测器 `Sam3Image._encode_prompt` 拼接文字、几何、视觉提示，`_run_encoder` 与图像序列交互，`_run_decoder` 使用 prompt 特征；开启联合分数时，类别概率乘全局概念存在概率，接着输出 mask 和框。[缓存](https://github.com/facebookresearch/sam3/blob/31cb7e624e4fe95301b1be1d4e809111593d2e45/sam3/model/sam3_video_base.py#L545-L636) · [融合](https://github.com/facebookresearch/sam3/blob/31cb7e624e4fe95301b1be1d4e809111593d2e45/sam3/model/sam3_image.py#L168-L299) · [联合分数](https://github.com/facebookresearch/sam3/blob/31cb7e624e4fe95301b1be1d4e809111593d2e45/sam3/model/sam3_image.py#L301-L356) | 全局概念存在、单目标跟踪存在、实例掩码质量的含义不同。文本直接进入检测，原生 tracker 通过视觉记忆传播；研究专用的“文本条件读写分数”必须自行实现。 |
| 帧级检测、传播和身份 | 3.0 `Sam3VideoBase._det_track_one_frame` 先生成当前帧检测与视觉特征，再只传播现有 tracks；`run_tracker_update_planning_phase` 将预测掩码与检测掩码关联、处理未匹配及重复、可对高置信重叠进行重新调节并更新记忆。执行阶段增删实例，然后构造输出。匹配允许多条 track 对同一检测，默认并非全局一对一最优分配。新 ID 取历史最大 ID 加序号。[主循环](https://github.com/facebookresearch/sam3/blob/31cb7e624e4fe95301b1be1d4e809111593d2e45/sam3/model/sam3_video_base.py#L381-L508) · [关联内核](https://github.com/facebookresearch/sam3/blob/31cb7e624e4fe95301b1be1d4e809111593d2e45/sam3/model/sam3_video_base.py#L163-L260) · [编号](https://github.com/facebookresearch/sam3/blob/31cb7e624e4fe95301b1be1d4e809111593d2e45/sam3/model/sam3_video_base.py#L780-L842) | 拟研究重现身份需要显式跟踪同一物理器械。检测引擎建立的新编号只能当模型预测。原始 `det_out` 有框、mask logit 和分数；外层返回的掩码已过滤，直接从最终输出无法恢复被删除候选。 |
| 空间记忆与指针读取 | 3.0 `Sam3TrackerBase._prepare_memory_conditioned_features` 选择邻近条件帧和有限非条件帧，加上空间/时间编码，再拼对象指针；记忆注意力融合当前视觉特征。构建配置为 `num_maskmem=7`、最多 4 个条件帧；“7”不能简化为会话最多保存 7 帧。默认 `apply_temporal_disambiguation=True` 会启用 `frame_filter`：将正存在概率重标定，乘预测 IoU 后按当前 batch 求均值并筛阈值，强制考虑最近一帧。[构建](https://github.com/facebookresearch/sam3/blob/31cb7e624e4fe95301b1be1d4e809111593d2e45/sam3/model_builder.py#L461-L494) · [打分与筛选](https://github.com/facebookresearch/sam3/blob/31cb7e624e4fe95301b1be1d4e809111593d2e45/sam3/model/sam3_tracker_base.py#L508-L557) · [空间记忆和指针读取](https://github.com/facebookresearch/sam3/blob/31cb7e624e4fe95301b1be1d4e809111593d2e45/sam3/model/sam3_tracker_base.py#L559-L789) | “加一个置信筛选”已是 3.0 原生能力。改变读集合时同时记录空间帧、指针帧及强制的条件锚，分别计数量、token 与字节。 |
| 3.0 写入 | `_tracker_update_memories` 将低分辨率 logits 上采样，作对象间抑制，调用 `_run_memory_encoder` 编码 mask 与当前视觉特征，更新条件/非条件输出中的 `maskmem_features` 与 `maskmem_pos_enc` 并刷新 `output_dict_per_obj` 视图。传播时的 `track_step` 另外生成 `obj_ptr` 与真实 `object_score_logits`。**前者写入路径中临时传给编码器的 object_score_logits 按掩码非空设为 ±10**，与传播头原始置信不同。[外层写入](https://github.com/facebookresearch/sam3/blob/31cb7e624e4fe95301b1be1d4e809111593d2e45/sam3/model/sam3_video_base.py#L1753-L1835) · [传播结果](https://github.com/facebookresearch/sam3/blob/31cb7e624e4fe95301b1be1d4e809111593d2e45/sam3/model/sam3_tracker_base.py#L995-L1044) | 门控若需要实例级置信，应在传播阶段取得。清理空间记忆、指针、对象视图需同步；删除一个字典键不能保证后续读取失效。 |
| 3.1 的替代路径 | `Sam3MultiplexBase.run_tracker_update_planning_phase`、`_associate_det_trk`、`_tracker_update_memories`；内层 `VideoTrackingMultiplex._prepare_memory_conditioned_features` 和 `_encode_new_memory`。桶分配可随动态补位变化。写入由 mask 通道联合编码，默认 `use_memory_selection=False`，有检测阈值 0.4、IoM 设置、周期 16 帧重调和确认策略。3.0 默认检测阈值 0.5、新建阈值 0.7；3.1 新建阈值 0.65。[3.1 外层](https://github.com/facebookresearch/sam3/blob/31cb7e624e4fe95301b1be1d4e809111593d2e45/sam3/model/sam3_multiplex_base.py#L1018-L1208) · [3.1 写入与 ID 排序](https://github.com/facebookresearch/sam3/blob/31cb7e624e4fe95301b1be1d4e809111593d2e45/sam3/model/sam3_multiplex_base.py#L2501-L2605) · [联合编码](https://github.com/facebookresearch/sam3/blob/31cb7e624e4fe95301b1be1d4e809111593d2e45/sam3/model/video_tracking_multiplex.py#L1644-L1809) · [3.1 构建配置](https://github.com/facebookresearch/sam3/blob/31cb7e624e4fe95301b1be1d4e809111593d2e45/sam3/model_builder.py#L984-L1047) · [3.1 关联设置](https://github.com/facebookresearch/sam3/blob/31cb7e624e4fe95301b1be1d4e809111593d2e45/sam3/model_builder.py#L1169-L1202) | 针对单个器械隔离或替换空间记忆在 3.1 需要保持同桶其余对象状态并重新编码受影响帧。3.0 做机制主实验，3.1 做原生强基线及可移植性验证，是工作量可控的选项。 |
| 输出与延迟 | 3.0 公共结果有 `out_obj_ids/out_probs/out_boxes_xywh/out_binary_masks`。空掩码/受抑制对象会被过滤。3.0、3.1 默认 `hotstart_delay=15` 可利用后续帧剔除早期错检，3.1 默认有 16 帧检测/后处理批次。[输出](https://github.com/facebookresearch/sam3/blob/31cb7e624e4fe95301b1be1d4e809111593d2e45/sam3/model/sam3_video_inference.py#L432-L524) · [热启动缓冲](https://github.com/facebookresearch/sam3/blob/31cb7e624e4fe95301b1be1d4e809111593d2e45/sam3/model/sam3_video_inference.py#L253-L357) · [3.1 配置](https://github.com/facebookresearch/sam3/blob/31cb7e624e4fe95301b1be1d4e809111593d2e45/sam3/model_builder.py#L1169-L1202) | “逐帧返回”不足以证明严格因果与零延迟。保留官方延迟测一组；严格流式单独将前视缓冲禁用（关联热启动相关参数同步调整）、单向、单帧批处理，测首次输出时间和稳态延迟，所有对照同设。 |

### 各候选的接入成本

六个候选共用前述仓库、分支与权重。建议首版在 3.0 上冻结检测、跟踪与文本编码器。公共预测器入口有 `torch.inference_mode()`；训练外挂小头可缓存、复制/序列化数值和标签后独立训练。要让损失穿过跟踪器或训练 LoRA/Adapter，需要另建可求导前向并处理离散关联与选择；官方训练文档给出的 Roboflow、ODinW 等示例不能证明有可直接运行的长视频策略训练配置。[公共接口装饰器](https://github.com/facebookresearch/sam3/blob/31cb7e624e4fe95301b1be1d4e809111593d2e45/sam3/model/sam3_base_predictor.py#L54-L121) · [训练文档](https://github.com/facebookresearch/sam3/blob/31cb7e624e4fe95301b1be1d4e809111593d2e45/README_TRAIN.md)

| 候选 | 内部接口、冻结 / 微调与最小代价 | 实施前要过的检查 |
|---|---|---|
| P1 污染修复 | 单卡保存短窗口检查点，钩住 3.0 读集合、规划、`_tracker_update_memories` 和 `_add_output_per_object`。复用相同输入帧、同查询检测及视觉特征，按时间顺序重放。冻结原权重，仅训影响估计小头。 | 回放必须复原 ID 分配与映射、对象增删/遮挡、记忆、指针和输出缓冲。无干预重放与原始连续推理必须在同一确定性设定下逐帧一致。单靠后处理接口无法验证。 |
| P2 集合条件淘汰 | 改 3.0 `frame_filter` 或 `_prepare_memory_conditioned_features` 中的候选索引生成，保护条件锚并明确指针配额；在相同前缀、相同检测下顺序分叉生成反事实标签。控制器离线训练，无需改 checkpoint。 | 实时只用已观测预测候选估计干扰原型；类别不能替代实例。分叉时用不可变缓存与独立状态，稀疏未来位置依旧需推进中间帧。 |
| P3 文本与身份状态 | 在 `run_backbone_and_detection` 采出原始候选及受控帧特征；外层选择同一目标时可完全外挂，只训小型关联头。若要改变 SAM 内部 track ID，在 `_associate_det_trk` / planning 中接入，再核查新建、删除。 | 计算候选召回上界。类别文本预处理与推荐路线一致；训练试验需注明是 GT 候选还是模型候选。 |
| P4 空间与指针预算 | 3.0 的 `_prepare_memory_conditioned_features` 可分别分配两条读路径，3.1 同名函数处理共享分桶。可先使用无训练预算枚举，再训小头。 | OOM 归因须拆分视频、缓存结果、空间特征和指针，校核真正驻留字节。3.1 聚合编码和动态 ID 分配使移植成本高。[3.1 读取](https://github.com/facebookresearch/sam3/blob/31cb7e624e4fe95301b1be1d4e809111593d2e45/sam3/model/video_tracking_multiplex.py#L1303-L1643) |
| P5 扰动恢复写入 | 若采用双分支未来损失，需可求导 `_encode_new_memory` 和后续 decoder 的有限时域展开。选择动作不可直接穿过不可导的形态处理、阈值关联和公共预测器；可先以冻结、离线采样的“写/不写”损失差蒸馏小头。 | 展开时冻结参数仍需保留梯度路径的激活。缓存控制器首选，双分支 End-to-End 的显存与复现条件未实测。 |
| P6 查询可信记忆 | 3.0 检测端提供文字，跟踪读端可加轻权重排序或固定分数，无需整网训练。 | 保留原生筛选、同预算多样性与简单加权对照。若声称减少驻留显存，应同步限制旧特征的存储。 |

### 权重、设备与复现门槛

- 官方权重页面均要求登录、接受条件且数据库授权后才可下载，3.1 模型页只托管 checkpoint。研究和复现须记录授权版本及 checkpoint 的 SHA256。当前未验证该用户下载权限。[SAM 3.0 权重](https://huggingface.co/facebook/sam3) · [SAM 3.1 权重](https://huggingface.co/facebook/sam3.1) · [SAM License](https://github.com/facebookresearch/sam3/blob/31cb7e624e4fe95301b1be1d4e809111593d2e45/LICENSE)
- 官方支持清单列 Python ≥3.12、PyTorch ≥2.7 和 CUDA 12.6+ 的兼容 GPU。读取工作站设备信息得到 RTX 4050 Laptop、6141 MiB 显存，默认 Python 3.11.7，另装 Python 3.12.2。单机可处理数据和缓存特征，尚无原版模型在此显卡长序列运行的实测。VIGIL 表 S15 的 SAM 3 单体在其 SA-V **VOS** 配置上为 6.2 GiB，另有公开问题报告 RTX 4090 24 GB 运行 3.1 默认视频例程 OOM。两者的版本、任务、对象数不同，均不能当作官方最低显存。[环境](https://github.com/facebookresearch/sam3/blob/31cb7e624e4fe95301b1be1d4e809111593d2e45/README.md#L66-L85) · [VIGIL 表 S15](https://arxiv.org/html/2611.38601v1) · [3.1 用户报告](https://github.com/facebookresearch/sam3/issues/511)
- 以单卡 24–48 GB 作为预算规划档位，首测固定默认 1008、关闭编译，1/2/4 个对象、32/128/512 帧和一段完整自然视频，记录预热后 `max_memory_allocated/reserved`、CPU RSS、FPS、首次输出、样本级失败。冻结头的独立 CPU 训练可与 GPU 特征提取分开；优先顺序执行 P1/P2 分叉。官方默认禁用旧非条件状态裁剪，且外层保留逐帧输出；启用 CPU offload、限制缓存与模型可读帧数是三项独立操作。外部窗口若重置 track，必须报告重置边界，不能用于证明跨窗恢复。资源不足时以共享服务器或已获授权的缓存执行，未完成长序列试跑前不承诺“单卡可行”。[内层状态与裁剪](https://github.com/facebookresearch/sam3/blob/31cb7e624e4fe95301b1be1d4e809111593d2e45/sam3/model/sam3_tracker_base.py#L1045-L1101) · [输出缓存](https://github.com/facebookresearch/sam3/blob/31cb7e624e4fe95301b1be1d4e809111593d2e45/sam3/model/sam3_video_inference.py#L526-L551)

-

