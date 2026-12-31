# 版本记录

## v1.2.0 · 室内迁移与部署

基于 v1.1.0 的 `6d711895f54af26f95d719deaf2af6ffb76758d2` 新增独立的室内检测入口。保留六类自训与道路数据历史报告，未续训历史模型。

- 两种预训练模型、六次末层迁移、两项留出评测和 20 条单图部署路径。按来源组复算，保留半精度超差及少数类局限。
- 增加[技术报告](docs/indoor/study.md)、[复现命令](docs/indoor/reproduce.md)、[交互回放](https://1b-debug.github.io/indoor/)与两段无声字幕视频。
- [发布页](https://github.com/1b-debug/coco2017-scratch-detector/releases/tag/v1.2.0)附源码、数值记录、研究稿、许可说明、视频与 SHA256SUMS。下载到同一目录，可用 `sha256sum -c SHA256SUMS` 或 PowerShell 的 `Get-FileHash -Algorithm SHA256` 逐项核对。

## v1.1.0 · 六类道路目标检测

基线为 v1.0.0，提交 `423217081f32c0f3393dd8d66f80d1ddb69e5ee5`。

更新定稿结果复核脚本，新增中文报告与视频。保留既有训练参数和评分表结构，复核入口直接读取历史结果，无需重新训练。

### 离线复核

按[首页](README.md)配置环境，在仓库根目录运行以下命令。

```bash
python -B replay_public.py
```

核对 18 次训练、38 份评分和 49 份迁移摘要。步长 4 分支在三个种子、各 3,000 步的配对实验中令小目标 AP 平均下降 0.078 点。该结论限于短训预算，无法判断充分训练后的表现。

### 报告与演示文件

下表列出仓内文件的 SHA-256。Markdown 按 UTF-8 和 LF 换行计算，二进制文件按原始字节计算。

| 文件 | SHA-256 |
|---|---|
| [docs/report.md](docs/report.md) | `40ff3af407523950a98cdc6c182cc63da132a60d1e346b195a93f4c5135f1179` |
| [results/demo.mp4](results/demo.mp4) | `2e6cc9c499e7120a4a0c3cbb973a240d0fc108b32a27e45fca666c7ede4b0726` |

本说明不另授许可。数据、模型及评测工具分别遵循原有条款。详见[许可与来源](LICENSE.md)。
