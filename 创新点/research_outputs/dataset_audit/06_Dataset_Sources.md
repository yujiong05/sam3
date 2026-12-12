# 统一来源与访问记录

本轮访问日2026-12-07。完整HTTP状态、获取字节和元数据响应保存在[evidence/access_log.json](evidence/access_log.json)及[supplemental_log.json](evidence/supplemental_log.json)。HF元数据含revision和gated字段，GitHub README API响应含文件SHA，Figshare和Zenodo响应含文件大小/校验值。对失败链接记录失败范围，不把本地网络错误推断为全球下线。

| 数据 | 原始论文或官方说明 | 项目/仓库 | 数据与许可入口 |
|---|---|---|---|
| Ref-EndoVis17 | [ReSurgSAM2 MICCAI2025](https://papers.miccai.org/miccai-2025/0774-Paper0617.html) | [数据加载与修订](https://github.com/jinlab-imvr/ReSurgSAM2/tree/main/datasets) | [HF标注](https://huggingface.co/datasets/HeverLaw/Ref-EndoVis17)，卡片CC BY-NC3.0；[原片](https://endovissub2017-roboticinstrumentsegmentation.grand-challenge.org/Data/) |
| Ref-EndoVis18 | [同上论文](https://papers.miccai.org/miccai-2025/paper/0617_paper.pdf) | [同上仓库](https://github.com/jinlab-imvr/ReSurgSAM2) | [HF标注](https://huggingface.co/datasets/HeverLaw/Ref-EndoVis18)；[原片](https://endovissub2018-roboticscenesegmentation.grand-challenge.org/Data/)，原片条款另核 |
| Ref-IMotion | [SurgRef AAAI2026](https://ojs.aaai.org/index.php/AAAI/article/view/38027) | [SurgRef](https://github.com/weimengmeng1999/SurgRef) | README数据准备段，完整包与统一许可未定位 |
| RSVIS / RS17/18 | [作者论文与说明入口](https://github.com/whq-xxh/RSVIS) | [RSVIS](https://github.com/whq-xxh/RSVIS) | README按Google邮箱申请数据，未提交申请，许可未从包核实 |
| LD-RSVIS | [2609.23067](https://arxiv.org/abs/2609.23067) | [团队仓](https://github.com/VAIL-Fan/LD-RSVIS)、[首作者仓](https://github.com/zanwang01/LD-RSVIS) | 当前未发现正式完整数据/许可发布 |
| UniPVOS | [UniSurgSAM 2604.03645](https://arxiv.org/abs/2604.03645) | [项目](https://jinlab-imvr.github.io/UniSurgSAM/) | 项目页及四源列表，统一包未定位 |
| iSurg / SA-SV | [2511.16618版本记录](https://arxiv.org/abs/2511.16618) | [SurgSLOT](https://github.com/jinlab-imvr/SurgSLOT) | README按来源获取，院内长视频不计已公开。源许可分别遵守 |
| SurgSLOT-demo | [同上](https://arxiv.org/abs/2511.16618v2) | [同上仓库](https://github.com/jinlab-imvr/SurgSLOT) | [HF demo](https://huggingface.co/datasets/HeverLaw/SurgSLOT-demo)，CC BY-NC-ND4.0，原EndoVis条款仍适用 |
| PhaKIR | [Data in Brief2026 DOI](https://doi.org/10.1016/j.dib.2026.113147)、[标注定义](https://arxiv.org/abs/2511.06549) | [挑战和原记录](https://zenodo.org/records/15740620) | Zenodo API restricted，CC BY-NC-SA4.0，申请研究使用 |
| CholecInstanceSeg | [Scientific Data2025](https://doi.org/10.1038/s41597-025-05163-w) | [作者仓](https://github.com/cai4cai/cholec_instance_seg) | [标注工程](https://www.synapse.org/Synapse:syn60239970/wiki/628710)、[对应图像工程](https://www.synapse.org/Synapse:syn64826192/wiki/630936)，实际文件syn66477541/syn66477699/syn70984058，数据许可需按下载页确认 |
| EndoVis17 | [挑战论文](https://arxiv.org/abs/1902.06426) | [挑战主页](https://endovissub2017-roboticinstrumentsegmentation.grand-challenge.org/) | Data页匿名403，不能据镜像无权限假设绕过原条款 |
| EndoVis18 | [挑战论文](https://arxiv.org/abs/2001.11190) | [挑战主页](https://endovissub2018-roboticscenesegmentation.grand-challenge.org/) | Data页匿名403 |
| GraSP | [Medical Image Analysis2025](https://doi.org/10.1016/j.media.2025.103726) | [BCV-Uniandes/GraSP](https://github.com/BCV-Uniandes/GraSP) | [作者Drive](https://drive.google.com/drive/folders/1uoxZQXdMcslkp0lWvd_w4G4XLfhO5Jx1)，代码MIT不等于数据许可 |
| CholecSeg8k | [原论文](https://arxiv.org/abs/2012.12453) | [作者Kaggle](https://www.kaggle.com/datasets/newslab/cholecseg8k) | [公开列表API](https://www.kaggle.com/api/v1/datasets/list?search=cholecseg8k)，未下载完整包；下载时核对卡片和原来源条款 |
| CholecT45/T50 | [官方论文、版本与划分](https://github.com/CAMMA-public/cholect50) | [官方仓](https://github.com/CAMMA-public/cholect50) | [完整集申请与公开挑战验证子集](https://github.com/CAMMA-public/cholect50/blob/master/docs/README-Downloads.md)，CC BY-NC-SA4.0 |
| Cholec80 | [CAMMA数据与原始出版物](https://camma.unistra.fr/datasets/) | [官方数据页](https://camma.unistra.fr/datasets/) | [官方匿名S3 ZIP](https://s3.unistra.fr/camma_public/datasets/cholec80/cholec80.zip)，约74.9GB，CC BY-NC-SA4.0，已验证Range206，未下载完整RGB |
| HeiChole | [官方基准页面与文献](https://www.synapse.org/Synapse:syn18824884/wiki) | [Synapse官方工程](https://www.synapse.org/Synapse:syn18824884/files/) | 登录/下载申请流程；机构邮箱硬要求本次未证实 |
| Appendix300 | [Scientific Data2026](https://www.nature.com/articles/s41597-026-07593-6) | [数据采集工具](https://gitlab.com/nct_tso_public/swarm-learning/appendectomy-gui) | [OPARA DOI](https://doi.org/10.25532/OPARA-1173)，论文CC BY；本轮DOI跳转网络失败 |
| CholecTrack20 | [CVPR2025原文](https://openaccess.thecvf.com/content/CVPR2025/papers/Nwoye_CholecTrack20_A_Multi-Perspective_Tracking_Dataset_for_Surgical_Tools_CVPR_2025_paper.pdf) | [官方仓](https://github.com/CAMMA-public/cholectrack20) | [Synapse](https://www.synapse.org/Synapse:syn53182642/wiki)、仓库LICENSE/DUA，以实际条款为准 |
| SAR-RARP50 | [挑战论文](https://arxiv.org/abs/2401.00496) | [官方评价工具](https://github.com/surgical-vision/SAR_RARP50-evaluation) | [UCL train](https://rdr.ucl.ac.uk/articles/dataset/24932529)、[test](https://rdr.ucl.ac.uk/articles/dataset/24932499)，CC BY-NC-SA4.0；[公开文件API](https://api.figshare.com/v2/articles/24932529) |
| Cataract-LMM | [Scientific Data2026](https://www.nature.com/articles/s41597-026-07464-0) | [作者仓](https://github.com/MJAHMADEE/Cataract-LMM) | [HF](https://huggingface.co/datasets/mjahmadi/Cataract-LMM)，manual gate，CC BY-NC-ND4.0 |
| ATLAS-120k | [2606.22124](https://arxiv.org/abs/2606.22124) | [官方处理工具](https://github.com/TimJaspers0801/ATLAS) | [HF](https://huggingface.co/datasets/TimJaspersTue/ATLAS-120k)，auto gate，CC BY-NC-SA4.0；原片另受来源平台条件约束 |
| ROBUST-MIS/MIPS | [原MIS描述](https://pmc.ncbi.nlm.nih.gov/articles/PMC8042116/)、[MIPS2026](https://www.nature.com/articles/s41597-026-06938-5) | [MIS官方Synapse](https://www.synapse.org/Synapse:syn18779624) | 原片及衍生标签按Synapse登录条件，未取得完整包 |
| Endoscapes | [技术报告](https://arxiv.org/abs/2312.12429) | [官方仓](https://github.com/CAMMA-public/Endoscapes) | [官方ZIP](https://s3.unistra.fr/camma_public/datasets/endoscapes/endoscapes.zip)，CC BY-NC-SA4.0，未实际下载 |
| MIGS / GNS | [Scientific Data2026](https://www.nature.com/articles/s41597-026-07535-2) | [作者数据记录](https://zenodo.org/records/18231909) | [Zenodo API](https://zenodo.org/api/records/18231909)，open、CC BY4.0。TaskII Raw仅JPEG，mask仍未取得 |
| SASVi | [2502.09653](https://arxiv.org/abs/2502.09653) | [作者HF目录](https://huggingface.co/SsharvienKumar/SASVi/tree/main/dataset) | semantic_segmentation.zip约5.01GB，自动语义标签，原片及原来源条款分别核对 |

## 可复查文件

- `access_log.json`列出原站、元数据API和作者README请求，包含失败请求。
- `*_api.txt`、`*_tree.txt`保留HF gated、license、revision和文件清单。tree分页达到1000时只代表已返回页面，不能认为全集文件总数。
- `*_readme.txt`为GitHub API原响应，`*_readme.md`为base64解码内容。
- `sar_train.txt`、`sar_test.txt`保留官方文件大小、MD5和许可。
- `download_log.json`和`sar_sample_download.json`记录完整取得文件的校验值。
- `annotation_checks.json`、`sar_sample_checks.json`、`demo_sample_checks.json`、`cross_package_pairs.json`是本轮解析输出。
- `migs_zip_probe.json`和`migs_video21_probe.json`记录远程ZIP目录与样本，不能当完整包下载。

没有从第三方聚合表的“Open”标签直接推定可下载。未核实字段在01保留为未知，未提供的入口不自行补造。
