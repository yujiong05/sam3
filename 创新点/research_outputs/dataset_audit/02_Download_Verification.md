# 下载与文件读取验证

本轮重新访问官方接口，文件保存在本目录downloads、samples、evidence。下载范围先检查公开大小，未提交账户凭据、研究申请或机构授权。HTTP Range仅用于匿名公开文件的正常部分读取，严格验证206和Content-Range。元数据可读与实际文件可读分别记录。

## 完整取得并检查的归档

| 文件 | 本地字节数 | 检查结果 | 文件范围等级 |
|---|---:|---|---|
| Ref-EndoVis17__Ref-Endovis17.zip | 18,293,039 | 3,039个ZIP条目，CRC无坏条目，3,000张主mask全部解码 | A标注包；全集RGB仍D |
| Ref-EndoVis18__Ref-Endovis18.zip | 25,098,848 | 2,310个ZIP条目，CRC无坏条目，2,235张主mask全部解码 | A标注包；全集RGB仍D |
| SAR-RARP50__video_34.zip | 241,387,140 | 105条目，CRC无坏条目；完整AVI解码及101张mask读取成功 | A这一条视频；全集B |

Ref17 SHA256为`7fdfee9be6279964f9c8cc0398f68bc7e614e09e5da170c0a66f7d4b2760f11e`。

Ref18 SHA256为`ecedd99e27233578b685274a201deb285a142bb7693f4750c12bca6c61badcc4`。

SAR video34 SHA256为`5cc8d98b335b5caa67594bdf6f9bc6cc8e2f36d43bfe6f87f2f62a00803f3b62`，本地MD5为`121c6f7af913cbd18a8a8b0064959aec`，与Figshare发布MD5一致。原始JSON见[下载日志](evidence/download_log.json)和[SAR日志](evidence/sar_sample_download.json)。ZIP均由标准zipfile读取并检查CRC，未将不完整.partial文件当作成功下载。

## SAR-RARP50完整视频样本

官方训练API返回逐文件列表与大小后，选择最小视频ZIP（video34，241MB），未下载25GB完整训练库。该包含video_left.avi、action_continuous.txt、action_discrete.txt和segmentation目录。原始AVI提取在samples/SAR-RARP50_video34/video_left.avi。

实测为1920×1080、60fps、6,047帧、100.783秒。顺序解码成功6,047帧，与头部帧数一致。101张mask编号0、60、120……6,000，间隔60，正好1Hz。mask像素值为0、1、2、3、4、5、7、8、9，该片段缺少值6并不代表全数据集无此类。对第0、3,000、6,000原帧读取RGB并与mask检查，尺寸均1920×1080。抽样叠加还需用于具体器械/部件语义审核，尺寸一致本身不证明物理身份。

这条样本可立即用于按原始时间推进和1Hz像素评测，尚无多台独立训练/验证/测试条件。它提供语义部件标签，不能自动当稳定实例masklet。[全部解码记录](evidence/sar_sample_checks.json)

## SurgSLOT-demo样本取得与跨包配对

发布大小591,625,380字节。首先尝试完整下载及分块下载，传输未完整完成，遗留`.partial`约60.7MB。本轮保留该失败记录，转为读取ZIP中央目录和指定小成员。未把完整包列A，也没有声称读取全部449张RGB。

目录确认EV17 seq5有300张RGB与300张mask、3张VOS初始化mask，EV18 seq2有149张RGB与149张mask、3张初始化mask。按每组首、中、末抽样，总共实际取得18个PNG，含6张RGB、6张全图mask、6张初始化mask。全部成功解压到samples/SurgSLOT-demo并读取，共传输约8.11MB（包括目录与请求内容）。

RGB抽样帧为17的0/150/299、18的0/74/148，均1280×1024；对应demo全图mask与独立Ref ZIP相同帧的索引mask全部逐像素一致，六组pixel_agreement均1.0。没有依据这种抽样推断完整449组全部一致。原生表达与obj_id来自Ref验证JSON，不来自demo自身。[样本日志](evidence/demo_sample_checks.json)、[配对结果](evidence/cross_package_pairs.json)

已渲染并查看抽样覆盖图，轮廓与实际器械区域在所见帧上对应，未见明显统一偏移。覆盖图为调试证据，未做逐像素人工质量认证。

![抽样Ref掩码叠加](evidence/sample_overlays.jpg)

## MIGS新数据样本

Zenodo18231909 API为open、CC BY4.0。Task II Raw Data.zip发布大小1,798,910,043字节，通过Range读取完整目录，得到13,235张JPEG、130个目录项，没有PNG mask或标注JSON。实际取回并读取101_F_O_frame_00000.jpg，RGB为1920×1080。首次成员读取发生SSL网络中断，重试成功。另查MIGS video dataset21.zip目录，222,550,411字节，仅375–380共6个MP4，未下载这些视频。不能据这两个包否定其他文件中可能存在的标注，但目前没有找到论文所称灰度mask的实际文件链，完整分割任务列E。[TaskII目录](evidence/migs_zip_probe.json)、[视频分包目录](evidence/migs_video21_probe.json)

## 其他数据的独立访问结果

| 数据 | 本轮实际动作与证据 | 尚未取得 | 状态 |
|---|---|---|---|
| 原EndoVis17/18 | 两Data页重新匿名GET均403 | 原RGB和挑战整包 | D |
| RSVIS | README API200，明确邮箱申请Drive | 原版RGB/表达包、mask | D |
| Ref-IMotion | 作者README200，源数据步骤可读；GraSP指代版待扩展版 | 完整表达/时间窗/统一mask包 | E该任务链 |
| LD-RSVIS | 两作者README200，coming soon/标题 | 所有核心数据文件 | E |
| UniPVOS | 项目HTML200，未找到统一数据托管下载链 | 四源统一表达/masklet包 | E统一任务链 |
| iSurg | README200，按源分发，demo实际样本另列 | 全部公开源原片，院内长视频 | D混合库 |
| PhaKIR | Zenodo API200，restricted，files为空 | RGB/mask/Cuts.csv | D |
| CholecInstanceSeg | README与两个Synapse实体200；匿名children API列出syn66477541标注ZIP、syn66477699 CSV、syn70984058图像ZIP | RGB/标注归档未下载 | D，完整登录/条款按原站 |
| CholecTrack20 | Synapse工程实体200；匿名children仅返回空列表 | 数据归档、条件/身份文件 | D，空列表不能解释为项目没数据 |
| GraSP | 官方README200，作者Drive文件夹200，介绍30/1fps与原片目录 | 实际tar.gz与mask文件 | C |
| CholecSeg8k | 官方Kaggle列表API200；下载API Range206，ZIP头及3,106,240,233 B大小确认。成员抽样未成功，zipfile报File is not a zip file | RGB和mask实际解码；错误不等于原数据包损坏 | C |
| Cholec80 | 官方S3 ZIP匿名Range206，读取64字节ZIP头，发布大小74,916,858,781 B | 未解码RGB；后续目录/文本探测见evidence | C公开大归档 |
| T45/T50 | 下载说明实查：完整集为申请表，挑战验证子集独立公开直链 | 完整视频、任务文件 | D完整集，C挑战验证子集 |
| HeiChole | Synapse页面200，工程存在 | 登录后的训练/测试文件 | D |
| Appendix300 | DOI请求SSL/连接失败；原始论文数据说明可读 | 文件目录和视频 | C，有入口未完成验证 |
| Cataract-LMM | HF API/tree200，gated=manual，匿名README resolve401 | 全部受控内容 | D |
| ATLAS-120k | HF API200，gated=auto，官方README需接受条款；RGB另有来源登录 | mask与原片 | D |
| ROBUST-MIS/MIPS | 官方论文和Synapse资源入口核对，未登录 | 原片/实例mask/骨架归档 | D |
| Endoscapes | 作者README200；官方S3 Range206，ZIP头及6,285,499,749 B大小确认 | RGB/COCO/语义与实例文件，未解码 | C |
| SASVi | 官方HF目录证实约5.01GB自动语义ZIP，本轮未取包 | 自动标签和原RGB | C |

Synapse只列公开元数据，未尝试以替换身份或凭据获取受限文件。部分匿名文件路由重试出现连接重置，其结果不能替代平台正式访问流程。README、工程实体和children清单保存在evidence；未取得许可正文的项目不标为可任意研究再分发。

## 工程问题与复验

环境原有requests、numpy、Pillow，缺少cv2。本轮将opencv-python-headless5.1.0.95安装到系统临时目录dataset-audit-deps，用于AVI解码，没有运行GPU模型。复验可在独立Python环境安装脚本requirements。

完整demo大文件下载失败后，已换用公开Range成员抽样，成功验证部分内容。未继续下载其他大规模无关录像。总下载量包括已完成归档、失败传输和请求开销，不能只用磁盘文件和计算网络总量。所有进行中的下载已结束，`.partial`不是可使用ZIP。

末轮Cholec80完成远程ZIP目录检查，证实80个MP4成员，单个压缩成员约249.7MB–5.626GB，完整包74.9GB。只取回README和两份tool presence文本，累计传输约50.6KB，没有视频解码。其整体状态为C，标签样本为部分验证，不再沿用需要申请的推测。T50挑战验证ZIP另实证Range206、322,635,563字节，完整T45/T50仍是申请表。[Cholec80目录](evidence/cholec80_zip_probe.json)、[公开直链探测](evidence/public_download_probes.json)、[Kaggle抽样失败记录](evidence/cholecseg8k_sample.json)

后续可按verification_scripts/README.md运行相同检查。临时依赖目录不属于交付物，脚本依赖和版本由requirements列明。重新下载时应先核查文件发布大小和许可版本，禁止把新的远程文件与旧SHA256混用。
