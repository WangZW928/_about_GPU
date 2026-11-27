# _about_GPU

GPU 学习导航：以 CUDA 编程与性能优化为主线，把入门练习、并行算法、硬件机制实验和算子优化放在同一个工作目录中，并用 tiny-gpu 拓展硬件架构与仿真学习。

这里整理 9 个仓库的用途与建议学习顺序。它们各自保留独立的 Git 历史；本项目只维护导航、克隆脚本和忽略规则，不复制提交这些仓库的源码，也不使用 submodule。

## 仓库用途

以下链接指向 WangZW928 账号中的仓库，其中部分为 Fork；原作者、上游来源与许可证以各仓库自身声明为准。内容说明依据各仓库 README，学习顺序是本项目的建议，不是原课程规定。

| 仓库 | 用途与主要内容 | 建议怎么用 |
| --- | --- | --- |
| [A-simply-CUDA-tutorial](https://github.com/WangZW928/A-simply-CUDA-tutorial) | 自维护的性能实验：Stream、Graph、合并访存、共享内存 bank conflict、寄存器与 occupancy、warp 调度、Nsight、reduction/scan、NCCL。[^1] | 已会写基础 kernel 后，用最小实验连接代码、硬件行为、计时结果和 profiler 证据 |
| [csc-CUDA-c](https://github.com/WangZW928/csc-CUDA-c) | CSC 的 CUDA C 入门课程练习，含编译、首个 CUDA 程序、错误检查、统一内存、Stream 与多 GPU 等。[^2] | 作为第一轮动手入口，先独立完成基础练习，再查参考实现 |
| [cuda-samples](https://github.com/WangZW928/cuda-samples) | NVIDIA CUDA Toolkit 示例，按入门、工具、概念、CUDA 特性、库与性能等类别组织。[^3] | 作为伴随查阅的 API 与功能示例库，不必逐个通读；示例集本身不等于完整验证或性能基准套件 |
| [LeetCUDA](https://github.com/WangZW928/LeetCUDA) | 与 PyTorch 结合的 CUDA 算子学习材料，覆盖基础 kernel、GEMM、Tensor Core、WMMA/MMA 和 FlashAttention 等。[^4] | 从基础算子逐步走向 GEMM 与 attention；先理解访存、分块和精度，再研究复杂流水线 |
| [Programming-Massively-Parallel-Processors](https://github.com/WangZW928/Programming-Massively-Parallel-Processors) | 围绕同名教材的章节材料、练习与代码，以及基于 NvBench 的性能实验。[^5] | 用于系统建立线程映射、数据局部性、reduction、scan、卷积、直方图等并行算法知识 |
| [HPC-course-C-](https://github.com/WangZW928/HPC-course-C-) | 中文高性能并行编程课程，涵盖现代 C++、编译优化、多线程、OpenMP/TBB、访存、GPU 与并行算法。[^6] | C++ 或并行基础薄弱时先补相关章节；已有基础可直接选读访存、GPU 和并行算法部分 |
| [summerschool-csc-hpc](https://github.com/WangZW928/summerschool-csc-hpc) | CSC HPC 暑校材料，包含 MPI、并行 I/O、MPI/OpenMP 混合编程，以及 OpenMP GPU offload 和 HIP。[^7] | CUDA 基础稳定后，用同一类问题比较不同编程模型，并拓展到集群与异构计算 |
| [tiny-gpu](https://github.com/WangZW928/tiny-gpu) | 用 Verilog/SystemVerilog 实现的教学迷你 GPU，包含架构与 ISA 说明、矩阵加法/乘法 kernel、仿真与执行轨迹。[^8] | CUDA 入门后作为硬件拓展分支，追踪线程分发、指令执行与访存；它是简化模型，不是 NVIDIA GPU 的复刻 |
| [tiny-cuda-nn](https://github.com/WangZW928/tiny-cuda-nn) | 高性能 C++/CUDA 神经网络框架，包含 FullyFusedMLP、多分辨率 HashGrid 编码、训练与推理接口，以及可选 JIT fusion。[^9] | 在掌握基础算子和 GEMM 后，研究编码、网络与融合如何组成完整应用；从二维图像拟合示例开始 |

## 推荐学习顺序

不建议把 9 个仓库机械地从头读到尾。主线是先写对程序，再理解并行算法，接着用性能证据解释瓶颈，再进入复杂算子，并通过 tiny-cuda-nn 学习神经网络框架与融合应用；官方示例在各阶段按需查阅。tiny-gpu 在 CUDA 入门后即可作为独立硬件分支展开，不要求先完成算子优化，也不作为后续 CUDA 学习的必修前置。

```mermaid
flowchart TD
    accTitle: CUDA learning path overview
    accDescr: 有需要时先补 C++ 与并行基础，再完成 CUDA 入门、并行算法、性能实验、算子优化和 tiny-cuda-nn 框架实践；官方示例随程查阅，另设 tiny-gpu 硬件仿真和 HIP/OpenMP 拓展分支。
    hpc_course["HPC-course-C-：按需补基础"] --> csc_cuda["csc-CUDA-c：入门练习"]
    csc_cuda -.-> tiny_gpu["tiny-gpu：硬件架构与仿真（可选）"]
    csc_cuda --> pmpp["Programming-Massively-Parallel-Processors：并行算法"]
    pmpp --> experiments["A-simply-CUDA-tutorial：性能实验"]
    experiments --> leetcuda["LeetCUDA：算子优化"]
    leetcuda --> tiny_cuda_nn["tiny-cuda-nn：神经网络框架与融合应用"]
    experiments --> summer_school["summerschool-csc-hpc：异构与集群拓展"]
    cuda_samples["cuda-samples：全程按需查阅"] -.-> csc_cuda
    cuda_samples -.-> experiments
```

### 1. 按需补 C++ 与并行基础

使用 HPC-course-C- 补齐指针、内存管理、构建工具和并行编程基础，再阅读 CPU 缓存、带宽与 GPU 专题。已有这些知识时可跳过入门部分，避免把学习 CUDA 变成完整重学 C++。

阶段检查：能解释线程并行与数据并行的区别，并独立构建一个小型 C++ 项目。

### 2. 写出可检查的 CUDA 程序

从 csc-CUDA-c 的编译、首个 kernel、错误检查和内存管理练习开始，同时在 cuda-samples 中查设备查询、向量加法和数据传输示例。课程包含较早的 profiler 材料；遇到工具或接口差异，以本机 Toolkit 和对应版本文档为准。

阶段检查：独立实现向量加法，对照 CPU 结果，处理非整块长度与 CUDA 错误，并区分传输时间和 kernel 时间。

### 3. 系统学习并行算法

进入 Programming-Massively-Parallel-Processors，先学线程组织、内存局部性与矩阵乘法，再练 reduction、scan、卷积和直方图。重点不是记住一份优化代码，而是说明工作如何分配给线程、数据在哪里复用、同步保护了什么。

阶段检查：对同一问题保留基础版与分块版，验证数值结果，并说明性能比较中的输入规模和计时范围。

### 4. 用性能实验解释硬件行为

使用 A-simply-CUDA-tutorial，把合并访存、bank conflict、寄存器压力、occupancy 和 warp 调度逐项联系起来。Stream 与 Graph 用于研究任务组织和提交开销，Nsight Systems 与 Nsight Compute 分别用于观察时间线与 kernel 指标；具体实验可按该仓库自己的指南展开。

阶段检查：完成一份“改了什么—预期影响—实测数据—profiler 证据”的记录。NCCL 放在具备多 GPU 条件时学习，单 GPU 阶段先完成其他实验。

### 5. 进入现代算子优化

在 LeetCUDA 中先做基础逐元素与归约类算子，再进入 GEMM 的分块、向量化访存和 Tensor Core 路径，最后阅读 FlashAttention。对比时统一输入、数据类型、计时范围和误差标准；仓库给出的性能结果属于其特定测试条件，不直接当成本机结果。

阶段检查：选一个算子逐步优化，保留各版本的正确性检查与计时记录，说明每次改动解决的瓶颈。

### 6. 从单算子走向神经网络框架

掌握基础算子与 GEMM 后，使用 tiny-cuda-nn 学习完整网络的训练与推理组织。不必先读完 LeetCUDA 的 FlashAttention；这里关注的是输入编码、MLP、优化器与融合的组合，而不是继续堆叠单个算子的技巧。

先阅读 C++/CUDA API 与配置，再尝试二维图像拟合示例，理解 `(x, y) → (R, G, B)` 如何经过输入编码和网络得到输出。随后对照 FullyFusedMLP 与 CutlassMLP，观察融合范围、共享内存需求和兼容性的取舍；有余力时再研究 PyTorch bindings 和可选 JIT fusion。FullyFusedMLP 的共享内存需求与网络宽度有关，JIT fusion 的收益也取决于模型与 GPU，不预设开启后一定更快。[^9]

阶段检查：固定输入、网络配置、批量大小与精度，分别记录训练和推理时间及输出误差，结合 profiler 解释融合减少了哪些中间数据移动或 kernel 提交。首次只跑通示例即可，再逐项改变配置；本次仅完成仓库获取与导航整理，未构建或测试框架。

### 7. 拓展到其他异构模型与集群

使用 summerschool-csc-hpc 的 GPU OpenMP 与 HIP 材料，对照 CUDA 理解执行映射和数据移动；需要多进程与多节点时，再进入 MPI、混合并行与并行 I/O。它是 HPC 拓展分支，不是学习 LeetCUDA 的前置条件。

### 可选分支：用 tiny-gpu 观察硬件执行

完成 CUDA 入门后，如果想理解线程如何被分发、指令如何执行以及访存如何协调，可以转入 tiny-gpu。先补数字逻辑、时序电路与 Verilog/SystemVerilog 基础，再按“架构说明 → ISA → 矩阵加法 → 矩阵乘法 → 仿真轨迹”的顺序阅读。[^8]

学习时重点追踪一次 kernel 从启动到完成经过哪些模块，以及各模块的状态与数据如何变化。它使用自己的简化 ISA 和执行模型，不直接运行 CUDA 程序；从中理解的通用机制需要与现代 GPU 的具体实现区分。

阶段检查：在配置好该项目仿真工具链后运行矩阵加法/乘法测试，结合执行轨迹解释线程分发、取指执行和访存过程。此处是建议练习，本导航项目未在本次更新中运行仿真。

## 获取本地工作目录

```bash
git clone https://github.com/WangZW928/_about_GPU.git
cd _about_GPU
bash clone-repos.sh
```

[clone-repos.sh](./clone-repos.sh) 将 9 个仓库克隆到本项目根目录，保留完整 Git 历史，不自动安装依赖或运行代码。再次执行时跳过已有独立仓库，不拉取更新、不覆盖本地修改；若同名路径不是独立 Git 仓库，则报错停止。

本地结构如下；这些子仓库目录只存在于本地，不随父项目发布：

```text
_about_GPU/
├── README.md
├── .gitignore
├── clone-repos.sh
├── A-simply-CUDA-tutorial/
├── csc-CUDA-c/
├── cuda-samples/
├── LeetCUDA/
├── Programming-Massively-Parallel-Processors/
├── HPC-course-C-/
├── summerschool-csc-hpc/
├── tiny-gpu/
└── tiny-cuda-nn/
```

运行 CUDA 示例通常需要 NVIDIA GPU、驱动、CUDA Toolkit，以及相应 C/C++ 编译器和构建工具。LeetCUDA、tiny-cuda-nn、NCCL、HIP 和 OpenMP offload 的具体依赖分别以各仓库说明为准；tiny-gpu 走 HDL 仿真工具链，不以 NVIDIA GPU 或 CUDA Toolkit 为前提，具体工具与兼容版本以其构建配置为准。这 9 个项目没有统一的构建环境。

部分项目另有 Git submodule 依赖，克隆脚本不自动递归获取。tiny-cuda-nn 的 CUTLASS、fmt、cmrc 等依赖需要在构建前初始化；先进入 `tiny-cuda-nn` 目录，再执行下面的命令。其他仓库也应先检查自身配置，在需要时于相应子仓库中执行：

```bash
git submodule update --init --recursive
```

## 更新与提交边界

更新某个子仓库时，先检查它自己的修改状态，再决定是否拉取：

```bash
git -C csc-CUDA-c status --short
git -C csc-CUDA-c pull --ff-only
```

父项目的 [.gitignore](./.gitignore) 使用白名单：默认忽略根目录所有条目，只放行本说明、忽略规则和克隆脚本。因此子仓库源码、构建产物和后续新增本地目录都默认留在本地。不要使用 `git add -f` 强制加入这些目录；未来需要发布学习笔记时，应先显式扩展白名单。

提交父项目之前检查：

```bash
git ls-files
git diff --cached --stat
```

初始版本应仅追踪 `README.md`、`.gitignore` 和 `clone-repos.sh`，没有子仓库文件或 gitlink。子仓库中的代码修改应在其自身仓库提交，不在本导航项目中重复提交。

本项目未统一编译或运行各仓库示例；学习路线是材料整理与实践建议，不代表兼容性或性能验证。各子仓库继续适用其各自许可证。

## 来源

[^1]: A-simply-CUDA-tutorial README：https://github.com/WangZW928/A-simply-CUDA-tutorial#readme
[^2]: CSC CUDA C README 与练习：https://github.com/WangZW928/csc-CUDA-c#readme 、https://github.com/WangZW928/csc-CUDA-c/tree/master/exercises
[^3]: CUDA Samples README：https://github.com/WangZW928/cuda-samples#readme
[^4]: LeetCUDA README：https://github.com/WangZW928/LeetCUDA#readme
[^5]: Programming-Massively-Parallel-Processors README：https://github.com/WangZW928/Programming-Massively-Parallel-Processors#readme
[^6]: HPC-course-C- README：https://github.com/WangZW928/HPC-course-C-#readme
[^7]: CSC HPC Summer School README：https://github.com/WangZW928/summerschool-csc-hpc#readme
[^8]: tiny-gpu README（架构、ISA、kernel 与仿真）：https://github.com/WangZW928/tiny-gpu#readme
[^9]: tiny-cuda-nn README（网络、输入编码、JIT fusion、示例与要求）：https://github.com/WangZW928/tiny-cuda-nn#readme
