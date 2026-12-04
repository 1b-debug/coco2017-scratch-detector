# 小目标训练分辨率对照

先用第二轮 2,400 张图模型的同一份 ONNX，在 500 张开发图上比较 384 与 640 推理。开发图只用于诊断，4,500 张固定验证图用于本轮训练对照的统一评估，且曾纳入更早的全量验证结果。图像 ID、类别和 COCOeval 评测设置沿用第二轮。 [上一轮固定清单](../results/scale/split_manifest.json)

训练仍用相同的 2,400 张 `train2017` 子集。四次都从第二轮自训 checkpoint 载入相同参数并新建 AdamW 优化器。训练分辨率为 384 或 640，分别用 2026、2027 控制数据顺序和增强，每组 4,500 次优化更新，batch 16，关闭 Mosaic。按固定预算取最终权重。每 750 步记录当前训练尺寸下的开发 AP，随后把所有模型统一用 640 输入重新跑开发集和固定评估集。后者才是训练尺寸效果的同口径对照。 [固定配置和源 checkpoint 哈希](../experiments/resolution.json)

## 开发集诊断

先按[第二轮复现说明](scale-protocol.md)安装环境、准备数据并生成 2,400 图模型，使用同一（CPU）执行后端。

```powershell
.\.venv\Scripts\python.exe evaluate_resolution.py --output results/resolution/diagnosis
.\.venv\Scripts\python.exe diagnose_resolution.py
```

第一条命令保存原始检测框和每个尺寸的 AP、每图中位数及 P95 时延。第二条命令在同一张图的两个尺寸间对齐标注 ID，记录漏检、小目标恢复、类别错误与定位偏差。示例分组阈值和 AP 的全局置信度排序使用不同口径。

## 受控训练和评估

下面的 PowerShell 循环以仓库根目录为起点。训练被意外中断时，保持该组的参数不变并在训练命令末尾添加 `--resume`。日志里的 `pretrained` 表示是否加载初始权重文件，这里用的是第二轮自训权重。

```powershell
$source = 'runs/scale-small/weights/selected.pt'
foreach ($seed in 2026,2027) {
  foreach ($size in 384,640) {
    $name = "resolution-$size-$seed"
    .\.venv-train\Scripts\python.exe train_scale.py small --config experiments/resolution.json --name $name --imgsz $size --seed $seed --initial-weights $source --select-final
    foreach ($split in 'development','evaluation') {
      .\.venv\Scripts\python.exe evaluate_resolution.py --weights "runs/$name/weights/selected.onnx" --split $split --sizes 640 --output "results/resolution/$name/$split"
    }
  }
}
.\.venv-train\Scripts\python.exe summarize_resolution.py
```

模型权重及断点位于 `runs/`。每个评估文件保留 500 或 4,500 个图像 ID 的摘要、ONNX 权重哈希、各类 AP 和计时口径。预测明细留在本地子目录，汇总脚本校验权重、训练清单与评估清单的一致性后生成曲线。
