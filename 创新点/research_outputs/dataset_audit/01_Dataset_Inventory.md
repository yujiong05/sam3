# 手术视频分割数据集可用性清单

访问日为2026-12-07，个别长任务跨越本地午夜时以evidence日志UTC时间为准。本次重新发起匿名请求和文件检查，前期七份报告仅用于识别研究需求。结果分为可获取性和任务支持度两项。A表示已取到所述范围的RGB与标注且通过读取，B表示样本或部分文件已验证，C表示明确入口存在而文件未验证，D表示登录、条款或申请受限，E表示尚未找到已发布的核心文件。完整集和样本的等级分别给出。

## 总览

| 数据集/版本 | RGB / 关键标注 / 全集等级 | 规模与时间性质 | 原生标注 | 首要用途 |
|---|---|---|---|---|
| Ref-EndoVis17，ReSurgSAM2精修版 | D / A标注包 / D，demo对应子集另列 | 10×300采样帧，7训练3验证；分钟尺度 | 实例化索引mask、训练帧属性、验证指代文本 | 文本分割与有限窗口恢复 |
| Ref-EndoVis18，精修版 | D / A标注包 / D | 15×149帧，11训练4验证 | 器械/组织mask、属性、文本映射 | 缺席、标签重现与器械/组织分层 |
| Ref-IMotion | D原片 / E完整文本包未找到 / E目标协议 | 319短片、21,350帧、718表达，论文值 | 论文报告运动表达、时间范围与mask | P3候选，暂未具备完整链 |
| RSVIS / EndoVis-RS17/18 | D / D / D | 版本独立于精修Ref，原片/表达需申请 | 所指目标mask和表达 | 原协议RVOS复现 |
| LD-RSVIS | E / E / E | 3,536裁剪段、1.09M帧 | 论文报告单/多/无目标表达与mask | 发布后的大规模外测 |
| UniPVOS / UniSurgSAM | C原始来源 / E统一包未找到 / E统一协议 | 四源重打包，不能把来源可用视为统一包可用 | 论文报告masklet、文本/音频、多粒度 | 公开包齐备后复现 |
| iSurg / SA-SV | 分源C/D/E / 分源 / D混合库 | 新版约176k帧，735段；含四段院内30min材料 | 整理后的实例masklet；无完整原生指代表达 | 长期视觉提示传播，按公开子集使用 |
| SurgSLOT-demo | B / B（另有完整Ref标注） / B，全包未完成 | 2序列目录含449采样帧，本轮实读6组RGB/mask | RGB、VOS mask、初始化文件 | 低成本冒烟，文本可从Ref合法配对 |
| PhaKIR | D / D / D | 8台完整手术，总323min55s；25fps视频，1Hz实例标注 | 实例mask、关键点、阶段、剪切表 | 长视频分割/资源测试，物理ID另核 |
| CholecInstanceSeg | D / D / D | 41.9k帧、85来源序列，混合1Hz和1/30Hz | 逐帧同类实例多边形、元数据 | 分割训练，跨帧ID需另核 |
| EndoVis2017原始 | D / D / D | 经典挑战序列，Ref重新采样与拆分另定义 | 器械/部件/类型mask，原始无自然语言 | 原任务复现，不能用类别色值当ID |
| EndoVis2018原始 | D / D / D | 场景语义数据，与Ref抽样不同 | 器械与组织类别mask | 场景分割与域测试 |
| GraSP | C / C / C | 前列腺手术，提供原视频和30/1fps两版 | 长程阶段/步骤，稀疏实例分割/原子动作 | 原片长程资源与稀疏标注测试 |
| CholecSeg8k | C / C / C | 8,080帧，来自Cholec80的短片 | 语义mask | 像素分割训练/跨域，有限时间跨度 |
| CholecT45 / T50 | D获取流程 / 无原生mask / D视频任务 | 45/50来源视频，发布1Hz抽帧；T50含45条Cholec80来源 | 类别、verb、target、triplet、阶段，5视频tip框 | 动作辅助数据，需另配分割标签 |
| HeiChole | D / 无目标mask / D视频任务 | 33台手术为文献规模，未从文件复核 | 阶段、动作/器械存在和技能等 | 资源/域测试，分割需新增GT |
| Cholec80 | C公开S3归档 / 无原生mask / C视频任务 | 80台胆囊切除，原始25fps | 阶段、器械存在 | 资源消耗，配派生标注需按源对齐 |
| Appendix300 | C / 无目标mask / C视频任务 | 330病例，完整去标识视频及100s片段 | 临床信息、可见时间点、严重度 | 长视频资源/泛化视频，分割监督缺失 |
| CholecTrack20，CVPR2025 | D / D / D | 20台，约35k个1Hz标帧，官方10/2/8划分 | bbox、三种轨迹ID、挑战条件，原生无像素mask | 身份/遮挡诊断，需另配mask才能做VOS |
| SAR-RARP50，官方UCL | B（完整video34） / B / B全集 | 50手术片段，54归档，60fps视频、1Hz语义mask | 9前景部件类mask与动作，非原生实例masklet | 即刻可得的连续RGB与像素监督 |
| Cataract-LMM，2026 | D / D / D | 3,000原视频，分割150源视频6,094帧，追踪170视频为论文值 | 实例分割、像素追踪、阶段、技能 | 获批后跨术式长程扩展 |
| ATLAS-120k，2026 | D（YouTube登录来源） / D（HF auto gate） / D | 100视频、14术式、42组织类、约120k帧，clip内可跳帧 | 组织语义mask、clip index | 解剖组织与上下文，非器械身份 |
| ROBUST-MIS / MIPS | D / D / D | 10秒上下文+末帧分割的设计，不能当密集长轨迹 | 实例mask，MIPS加骨架关键点 | 跨域实例分割，长程masklet条件不足 |
| Endoscapes2023 | C / C / C | 201来源、58,813个1Hz ROI帧；公开Seg50仅493标帧/50视频 | 语义/单帧实例、框、CVS | 解剖分割、稀疏评估 |
| MIGS / GNS，2026 Zenodo18231909 | B（实际JPEG样本） / E所需mask未定位 / E分割链 | 分中心青光眼手术；公开TaskII Raw包13,235JPEG | 论文声称语义mask，实查该包未见mask | 原片候选，暂不列核心分割数据 |
| SASVi语义自动标注 | C原片 / C自动标签 / C | 公开5.01GB标签归档入口 | 模型生成语义掩码 | 弱监督训练，独立测试需人工GT |

每行的详细URL、论文、仓库、许可证入口见06，实际请求与样本范围见02。A标注包只表示该包完整读取，整体等级仍取RGB、所需标注与协议三者中的最弱环节。

## 标准化信息卡

下列卡片补齐表格中的使用细节。所有未明确给出的最长单段帧数、逐段时长、分辨率、实际医院、精确FPS、匿名化剪切记录及是否需要机构邮箱均为未核实。论文规模和文件实测分开列出，未知值不可由总数和片段数推算为真实最长时长。

### Ref-EndoVis17 / 18

来源为机器人内镜场景，精修版来自ReSurgSAM2。17主掩码实读3,000张，18实读2,235张，采样编号分别为0–299、0–148。1Hz及约300/149秒来自整理方表格，PNG本身不含时间戳。17及18的RGB尺寸、跨包配准和可用序列由本次配对结果确定，见03。原挑战RGB需要原站流程，当前匿名页403。两标注包无登录可得，17数据卡CC BY-NC3.0，18数据卡需以本次API记录和原片条款共同核对。自然语言对特定obj_id，含动作/位置，训练格式与验证不同。没有独立的逐帧动作成立区间、真实遮挡标签或物理再入ID保证。官方划分可用于测试，demo重合验证序列一旦调参应改列开发集。[作者布局](https://github.com/jinlab-imvr/ReSurgSAM2/tree/main/datasets)

### Ref-IMotion

源为EndoVis17/18、CholecSeg8k、GraSP，论文列319短片和718表达。原始平均约67采样帧只是总量比值，不能换算每段秒数。仓库给出源数据准备步骤，GraSP指代版明确待扩展版本后发布，未找到完整可下载的文本—mask—时间窗包。原始GraSP可获得也不能补回缺失表达。无统一数据许可已核实记录，整套数据列E。优先用于P3的数据目标，获得之前不能形成训练或盲测条件。[作者仓库](https://github.com/weimengmeng1999/SurgRef)

### RSVIS / EndoVis-RS17/18

原作者仓库给出Google邮箱申请Google Drive的数据取得方式，尚未提交申请。RS与Ref的目标可见性、采样和表达协议不同，不能混用。RGB、文本及掩码的独立当前文件清单未取得，全部保留D。平均150帧等二手汇总不作为本轮实测规模。用于原版SOTA协议时须取得作者划分。[RSVIS](https://github.com/whq-xxh/RSVIS)

### LD-RSVIS / UniPVOS

LD-RSVIS论文为2026预印本，论文值3,536段、58,666表达、30器械类/25术式，源视频级2,853/683训练测试切分。当前两个作者仓分别coming soon和标题页，未找到完整数据许可或文件。UniPVOS是UniSurgSAM四源重构的多模态多粒度集合，项目页不构成统一发布包的证明。两者核心包列E。单/多/无目标表达与全程同一对象消失/重现应分别评估。[LD](https://arxiv.org/abs/2609.23067)、[UniPVOS](https://jinlab-imvr.github.io/UniSurgSAM/)

### iSurg / SA-SV / SurgSLOT-demo

SA-SV旧版约61k帧、1.6k masklets，新版iSurg约176k帧、2.45k masklets，覆盖六类术式且含院内材料。按来源取得，不能把院内四段30分钟列入可下载核心实验。demo只有EV17 seq5和EV18 seq2，1Hz序列仍可研究分钟尺度传播，不能当原始高帧率视频。demo卡片CC BY-NC-ND4.0且原来源条款仍需保留。训练类别文字属于语义监督，完整验证指代句来自Ref标注时应声明跨包组合。[SurgSLOT](https://github.com/jinlab-imvr/SurgSLOT)

### PhaKIR

8台胆囊切除、3中心，累计323min55s，约28–57min/台。原视频25fps共485,875帧，1Hz的19,435帧实例mask和关键点，阶段密集标注。Cuts.csv记录去隐私剪切，跨剪切的身份不可自动延续。颜色通道分类型和同类对象，不足以证明离场后同一物理器械。Zenodo API明确restricted，CC BY-NC-SA4.0，提交研究用途等待审核，机构邮箱要求本次未证实。挑战训练集并不提供独立挑战测试GT，扩展需按手术/中心留出。[Zenodo](https://zenodo.org/records/15740620)

### CholecInstanceSeg

Strasbourg既有胆囊切除来源，85个来源序列、41.9k帧、64.4k实例为作者值。17段CholecSeg8k、15条T50-full、35条T50-sparse、28条Cholec80-sparse是分区计数，来源重合导致分区数不能直接当独立手术总数。full沿T50发布的1Hz帧，sparse为每30个1Hz帧取1。LabelMe多边形、实例标签和CSV映射原来源。两个Synapse工程分别提供标注和对应图像，2025年更新图像入口已核实实体存在。未实际取得归档，跨帧稳定ID尚未检查。适合分割训练，若追踪须检查实例标签命名和边界事件。[作者README](https://github.com/cai4cai/cholec_instance_seg)

### 原始EndoVis2017 / 2018

公开挑战原片经注册/申请流程，当前Data页匿名403。两年的器械/类型/部件或组织语义标注不同，真实数量、分辨率和FPS需按取得的版本文件核对。本文不沿用精修Ref的10/15序列作为原始挑战全规模。原始无自然语言表达，类别色值也不等同实例masklet。独立评测应保留各挑战原协议。[17](https://arxiv.org/abs/1902.06426)、[18](https://arxiv.org/abs/2001.11190)

### GraSP

来源为前列腺手术，论文发表于Medical Image Analysis2025。作者Drive文件夹实际可访问，公开介绍30fps、1fps、原始视频和稀疏mask版本。分割目录示例编号相隔数百到上千原帧，长程阶段/步骤标签不等于长程逐帧分割。文件夹页面200尚不等于压缩文件下载成功，列C。代码MIT许可不能自动套用数据，数据独立条款仍需核实。原生无指代文本，Ref-IMotion的GraSP表达是另一个尚未发布完整包。[GraSP](https://github.com/BCV-Uniandes/GraSP)

### CholecSeg8k

8,080帧来自Cholec80的17源视频，片段化采样，不是17台完整逐帧分割手术。发布RGB、彩色语义mask和其他标注视图；需按官方颜色表解码，不能把RGB mask颜色通道当实例ID。Kaggle API列表可访问，实际归档未下载，列C。类别模板是新增构造文本，物理ID或长期masklet需补充关联。[Kaggle](https://www.kaggle.com/datasets/newslab/cholecseg8k)

### CholecT45 / T50、Cholec80、HeiChole

前三者胆囊切除视频与动作/阶段标签，T50有100类动作三元组和5视频工具tip框，已有分割派生数据需要单独取得。T45是T50的较早版本，不能当独立训练来源叠加。HeiChole为多中心胆囊切除，Synapse需账户/流程，测试数据是否全部公开未验证。均适于读取长RGB测试资源消耗，原生标签无法计算像素分割精度、文本实例定位或ID Switch。T50及Cholec80的CC BY-NC-SA4.0已见官方文档，Cholec80已找到匿名S3直链，74,916,858,781字节，Range206，完整视频未下载。T45/T50完整集需申请表，挑战验证子集有独立直链。其他数据按原条款核对。[T50](https://github.com/CAMMA-public/cholect50)、[CAMMA](https://camma.unistra.fr/datasets/)、[HeiChole](https://www.synapse.org/Synapse:syn18824884/wiki)

### Appendix300

2026年Scientific Data数据论文，五机构330病例。提供去标识完整视频、病例临床元数据、每例全阑尾可见时间点附近100秒片段及对应图像，CC BY。完整录像可能多文件顺序组成，去除腹外片段产生时间边界。DOI接口本轮网络失败，未完成下载，列C而非E。没有工具/组织mask或实例轨迹，适合资源实验，无法直接支持P1的像素损失或P2身份监督。[论文](https://www.nature.com/articles/s41597-026-07593-6)

### CholecTrack20

20台胆囊切除，25fps原片、1Hz标注约35k帧/65k工具实例，官方10训练2验证8测试。bbox、器械类、操作者、阶段、可见/体内/术中三种ID定义及遮挡/血液/烟雾等挑战条件，是调查中物理身份定义最值得进一步获取的一组。没有原生像素mask，不能直接以bbox计算VOS J&F。需Synapse权限流程，项目实体匿名存在但本轮未取得任务文件。[CVPR2025官方仓](https://github.com/CAMMA-public/cholectrack20)

### SAR-RARP50

50台RARP缝合段，因部分手术分文件而有54个归档。官方UCL/Figshare训练和测试文件公开，CC BY-NC-SA4.0。已完整下载最小训练video34归档，实际读取结果见02。原视频60fps，1Hz语义部件掩码和10Hz动作标注属于不同频率。左右/器械部件语义类不能当跨帧物理实例，转whole-instrument或masklet是新增重整。官方训练/测试源隔离，能按原协议做语义分割，新增文本和masklet须单列表。[官方训练集](https://rdr.ucl.ac.uk/articles/dataset/24932529)、[测试集](https://rdr.ucl.ac.uk/articles/dataset/24932499)

### Cataract-LMM

两家Tehran医院的超声乳化视频，2026数据论文。3,000原录像与四任务子集分目录，不能假设每段都具备分割和追踪。HF API明确gated=manual，匿名README下载401。论文称publicly released和实际需要人工授权同时成立。CC BY-NC-ND4.0，机构邮箱硬性要求未从本轮核实。原生无指代文本，声称像素追踪的170视频及其ID与时间标注需获批抽查。[HF](https://huggingface.co/datasets/mjahmadi/Cataract-LMM)

### ATLAS-120k

多术式组织语义分割，2026预印本，100源视频、14术式、42组织类。15fps全局帧索引、clip_index和手术内容过滤索引，clip内可非连续。HF auto-gate，RGB主要来自需登录和年龄验证的YouTube来源，3个失效源的视频处理帧随HF包提供。未使用账户或绕过流程。无实例身份和自然语言指代，适合组织视频分割，身份研究条件不足。[官方处理工具](https://github.com/TimJaspers0801/ATLAS)

### ROBUST-MIS / MIPS、Endoscapes、MIGS、SASVi

ROBUST-MIS/MIPS为真实腹腔镜多域实例/骨架数据，Synapse需账户。10秒上下文与末帧标注无法推出每秒masklet。Endoscapes是公开胆囊ROI，1Hz中间帧和30秒级分割标注，Seg50公开、Seg201私有，数据CC BY-NC-SA4.0。MIGS是2026新数据，Zenodo open、CC BY4.0，实查TaskII Raw包只有13,235张JPEG，已成功读取RGB，但PNG掩码尚未定位，不能列作已可训练分割。SASVi发布的约5GB归档为自动语义标注，原视频另取，适合弱监督，独立测试仍需真实人工标注。[ROBUST](https://www.synapse.org/Synapse:syn18779624)、[Endoscapes](https://github.com/CAMMA-public/Endoscapes)、[MIGS](https://zenodo.org/records/18231909)、[SASVi](https://huggingface.co/SsharvienKumar/SASVi/tree/main/dataset)
