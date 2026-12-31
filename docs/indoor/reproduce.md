# 室内实验复算

## 最短路径

在仓库根目录新建 Python 3.11 环境。只复算公开统计时，仅需 NumPy。

```text
python -m pip install numpy==2.4.6
python -m indoor.verify results/indoor
python -m indoor.verify results/indoor --bootstrap
```

预期室内、通用和部署分别核对 2648、6856、2000 行，最后一条命令额外复算配对重抽区间。它们是模型与样本的组合次数。完整划分只有 331 和 857 张，部署是室内留出集内的 100 张。公开版保留按分数排序的匹配位、忽略位、匿名分组序号、阈值计数和计时。每个整数掩码最低位对应 IoU 0.50，第十位对应 0.95。重抽时重复整组，分数相同按固定输入顺序保序。原图、标注坐标、原始权重及本机引擎不随仓库提供。

## 从头建立环境

原环境为 Windows x64、Python 3.11.7、i7-14650HX、RTX 4060 Laptop 8 GiB、驱动 573.22。训练与 CUDA 对照需要支持对应 CUDA 运行库的 GPU。脚本在项目根目录调用，以下以相对路径表示本地数据与输出，运行前创建独立的数据目录。所有训练和原始结果留在本机，输出目录请放在受版本控制目录之外。

```text
python -m pip install -r requirements-check.txt
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip check
python -m pytest -q indoor
```

另开独立环境跑 ORT CUDA。按相同方法安装依赖，把 requirements-cpu.txt 中的 onnxruntime 换成 onnxruntime-gpu==1.24.4，确保两种包不共存。TensorRT 路径另装 NVIDIA 的 tensorrt-cu12-bindings 和 tensorrt-cu12-libs 10.9.0.34，以及 nvidia-cuda-runtime-cu12 12.6.77，可用独立环境或进程级模块目录。在本机只反序列化刚从已验证输入构建的引擎。驱动、算子和构建选择的差异可能改变结果。

## 数据和来源

- [Fahad 2025，Indoor Object Detection Dataset v2](https://doi.org/10.17632/3ggxwf2vpr.2) 使用 CC BY 4.0。下载 Mendeley 版本 2 内的 Indoor Objects.v1i.voc.zip，将内包放为 ../inputs/voc.zip，不解压图片。仅使用 valid 和 test，重新按来源分组。摘要在 indoor/audit.py。
- [COCO val2017](https://cocodataset.org/#download) 使用 ../coco/val2017 和 ../coco/annotations/instances_val2017.json。遵循[使用条件](https://cocodataset.org/dataset/termsofuse.htm)，标注 CC BY 4.0，研究使用许可编号 4 的图像，原作者和原链接保留在数据元信息中。
- [YOLOX 固定版本](https://codeload.github.com/Megvii-BaseDetection/YOLOX/zip/6ddff4824372906469a7fae2dc3206c7aa4bbaee) 保存为 ../inputs/yolox2.zip。上游代码 Apache-2.0。两份权重分别来自 [Nano](https://huggingface.co/RomDev2/yolox-nano/resolve/c2961a94c8210cc42552b44f7a74b478a03ae917/model.safetensors)、[Tiny](https://huggingface.co/RomDev2/yolox-tiny/resolve/212f692782a775428158df2bc32801258fbf4cb9/model.safetensors)，按模型卡标注 Apache-2.0 使用，分别改名为 nano.safetensors、tiny.safetensors。三者放入 ../inputs，由 indoor/models.py 核验摘要后读取。第三方格式转换与论文各版权重的一致性未逐元素核对。

## 运行顺序

先建好输入目录和输出的父目录。首次运行时，示例中的各个输出末级目录应不存在。只有恢复中断训练时才重用原来的训练目录。训练与测试文件包含来源编号和预测坐标，请勿随统计表一起发布。

固定 OMP_NUM_THREADS、MKL_NUM_THREADS、OPENBLAS_NUM_THREADS 为 1，串行执行。下例每项使用不同输出目录。先核对标签和模型，再跑开发集。

```text
python -m indoor.audit ../inputs/voc.zip
python -m indoor.models ../inputs
python -m indoor.pilot ../inputs ../dev
python -m indoor.native ../inputs ../coco ../native
python -m indoor.export ../inputs ../graphs
python -m indoor.trt ../graphs ../engines
python -m indoor.parity ../inputs ../graphs ../probe-cpu cpu
python -m indoor.parity ../inputs ../graphs ../probe-gpu cuda
python -m indoor.parity ../inputs ../engines ../probe-trt trt
python -m indoor.parity ../inputs ../graphs ../probe-tcpu torch-cpu
python -m indoor.parity ../inputs ../graphs ../probe-tgpu torch-cuda
```

下列训练命令对 nano、tiny 与 1701、2903、4307 的六组组合分别执行。只使用 selection.json 中 chosen 指向的已更新权重。示例选中第 1 轮，其他环境以实际开发记录为准。中断测试可加 --interrupt 1，预期退出码 75，再用同一配置去掉该参数续跑。只使用自己生成的检查点。

```text
python -m indoor.train ../inputs ../fit-nano-1701 nano 1701 6 2
python -m indoor.evaluate ../inputs ../base-nano nano torch-cuda 32 indoor general --coco ../coco
python -m indoor.evaluate ../inputs ../eval-nano-1701 nano torch-cuda 32 indoor general --coco ../coco --weight ../fit-nano-1701/epoch1.safetensors
python -m indoor.evaluate ../inputs ../bench-nano-ort-32 nano ort-cuda 32 speed --graphs ../graphs
python -m indoor.evaluate ../inputs ../bench-tiny-trt-16 tiny trt 16 speed --graphs ../engines
python -m indoor.report ../base-nano/indoor.jsonl
python -m indoor.report ../base-nano/general.jsonl
python -m indoor.report ../bench-tiny-trt-16/speed.jsonl
```

报告命令以 pycocotools 重新匹配本地框，输出 AP、分类型计数及部署计时。原始 Nano 的室内 AP 约为 24.69。按两个模型分别跑一次原始权重和三个更新权重，得到 8 份双划分记录。再逐个替换模式与位宽运行 speed。PyTorch 无需 --graphs，ORT 使用 ../graphs，TensorRT 使用 ../engines。所有组合的输出目录应各自独立。

显存另测，避免查询开销计入时延。Windows 上可运行 `python -m indoor.vram ../inputs ../engines tiny trt 32 ../memory-tiny-trt-32`，按上述规则替换其余 GPU 组合的模型、后端、目录和位宽。该程序依赖 Windows 进程显存计数器，本地输出含进程标识。开发集预热 10 张，再从头取 100 张，每张同步后读取一次专用显存，取各适配器之和的最大值。此值可能遗漏内核内瞬时峰值。公开的 telemetry.json.gz 保存相对时间、读数和原进程峰值工作集，移除了计数器名称。paired-errors.json.gz 记录每帧参考框数、未匹配数、新增数和匹配框的 IoU、最大边缘差及分数差。公开复算从这些衍生量开始，无法恢复原图或重新运行框匹配。

部署模式为 torch-cpu、torch-cuda、ort-cpu、ort-cuda 和 trt，分别用 32 与 16，两个模型共 20 路，使用相同未更新权重。CPU 半精度可能很慢。每路预热 10 张，固定随机种子 38127 从测试集取 100 张。使用 1 个进程、固定形状、同步单流。时间从内存中已解码图片计至返回 CPU 框，包含格式转换与复制。TensorRT 默认流可能产生额外同步。实际执行器以 profile 为准，半精度的图可能包含全精度算子。
