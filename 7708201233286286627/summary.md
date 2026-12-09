# 第三章 nano-vllm 源码解读：1200 行读懂一个推理引擎

- 来源：抖音 @小笨刀客｜时长 36:41
- 上一章：第二章 推理引擎核心技术（讲机制）｜本章：讲这些机制在代码里长什么样

## 为什么读 nano-vllm

VLLM / SGLang 动辄 10 万行以上，"很难指着某一行说批处理就是在这里拼起来的"。nano-vllm 由南京大学邢开等人开源，**约 1200 行有效代码**（含依赖总计 1385 行，MIT 协议），模型用 Qwen3-0.6B。

定位类比：nanoGPT 教你写 transformer 训练循环，nano-vllm **教你解决推理特有的三件事——batch 怎么动态组装、KV 怎么分块存放、何时 prefill 何时 decode**。它是"结构裸露的样板房"，省掉海量模型适配、量化和集群编排。

## 四层架构

| 层 | 组成 | 职责 |
| --- | --- | --- |
| 接口层 | `LLM` | 收请求，启动时固定显存比例、最大批大小、KV 块大小等全局约束 |
| 引擎层 | `LLMEngine` | 持分词器、调度器、执行器，跑循环：拿批次→前向+采样→写回状态 |
| 调度层 | `Scheduler` / `Sequence` / `BlockManager` | 决定这一步跑谁、KV 放哪 |
| 执行层 | `ModelRunner` / `Qwen3` / `layers` | 真正构造 GPU 张量、写 KV、调 FlashAttention |

一个常考问题：**BlockManager 为什么放在 engine 而不在 layers**——它只维护物理块号、引用计数和哈希，是纯 CPU 账本，完全不碰矩阵乘法。

## 一次请求的完整数据流

1. `LLM.generate` 用分词器编码成 token id，创建 `Sequence` 进 `waiting` 队列
2. 主循环每轮调 `step()`：`schedule()` 按 token 预算和 KV 余量选出序列，标记这轮是 prefill 还是 decode
3. `ModelRunner` 打包成 GPU 张量、设全局 context、调 Qwen3 前向；attention 把新 KV 存进物理缓存，再算注意力
4. 输出 hidden state 过 LM head 得分，按温度采样出一个 token
5. `post_process` 写回序列，判 EOS / max_tokens，结束的释放 KV 块
6. 全部完成后**按 SEQ ID 排序再 decode**（短请求先结束，完成顺序≠提交顺序）

**关键前提：nano-vllm 默认 prefill 与 decode 绝不混批**——每轮要么全做计算密集型 prefill，要么全做访存密集型 decode。这跟 VLLM V1 的混批设计相反，是为了代码可读性。

## 值得记的工程细节

- **block size 默认 256 而不是 VLLM 的 16**：不是折中值，而是底层 FlashAttention 分页 kernel 要求 page block size 必须是 256 的倍数。VLLM 用自己的 PagedAttention 内核，才能设 16
- **强制温度 > 1e-1**：采样器只实现了一条随机采样路径，温度 0 会除以零。想要确定性输出，设一个很小的正数
- **采样 = Gumbel-Max 技巧**：`argmax(P / E)`（E 为标准指数分布随机数）严格等价于按 P 抽样，全是逐元素运算 + 一次 argmax，能被 torch.compile 完全融合，省掉 multinomial 的前缀和与二分查找
- **RMSNorm 把残差相加吞进去**，且在 FP32 里做残差相加和平方求方差，避免 BF16 下损失精度
- **RoPE 只作用于 Q 和 K，不碰 V**（位置信息只需体现在注意力分数上）；28 层共享同一份 cos/sin cache
- **QKV 合并成一个大 GEMM 再切分**：一次大 GEMM 比两次小 GEMM 更能吃满 GPU，输入只读一次、kernel 启动减半
- **张量并行**：ColumnParallel（沿输出维切，无需通信）和 RowParallel（沿输入维切，末尾 all_reduce，bias 只在 rank 0 加）。embedding 用 all_reduce、LM head 用 gather——因为词表并行在输入侧是求和、在输出侧是拼接
- **sequence 的 `__getattr__` 是点睛之笔**：TP 下主进程每步要把 Sequence 发给子进程，prefill 需要完整 token id，decode 只需最新一个词，所以只打包单个整数列表和几个长度数字，省掉每步搬运几千个历史词的开销

## PagedAttention 的实现

`BlockManager` 约 120 行管理这本纯 CPU 账本：块记录物理引用计数、哈希、内容。

- **完全不需要写时复制（copy-on-write）**：凡被共享的块都是已填满 256 词的不可变块，新词永远写进自己独占的最后一块
- **空闲队列用 FIFO + 倒序释放**：请求结束时块按逆序入队尾，于是"最可能是公共前缀"的开头块排最后、留存最久
- **哈希是链式的**：`XXH64(前一块的哈希 + 本块 token 字节流)`。因为即使两块文字一样，只要前面历史不同，注意力算出的 KV 就截然不同，绝不能混用
- **最后一块永远不查表命中**：因为 prefill 需要最后一个 token 的 logits 才能采下一个词，如果全部命中、一个词都不跑，就拿不到 logits
- 粒度账：默认块 256 时，两条请求若有 600 词公共前缀，只能复用前 2 块共 512 词，其余 88 词重算

## 调度器（90 多行）

- `waiting` 双端队列放新请求/未算完/被抢占的序列；`running` 放正在逐次生成的
- **prefill 优先且绝不混批**：只要 waiting 能选出至少一条就全做 prefill，一条都选不出才转去 running 做 decode
- 三个 break 出口：① 队头 `can_allocate` 返回 -1（空闲块不够）→ 当场 break，哪怕后面的请求更短也不越过队头（严格 FCFS，代价是队头阻塞）；② 剩余预算不够本条所需且已有序列→收手；③ 预算恰好归零→退出
- **只有本轮第一条序列允许 chunked prefill**：被截断后预算立刻归零，下一轮走 else 分支按剩余词数继续切，所以被分块的序列必定独占整步，代价是 ITL 被拉长
- **抢占策略选重计算而非 swap**：释放所有物理块、重置、插回 waiting 队头。因为 `deallocate` 不清空块哈希，旧的块还没被覆盖时下次重新 prefill 能直接命中前缀缓存

## ModelRunner（257 行，全章最大）

启动 6 步：初始化 NCCL → 建 Qwen3 加载权重 → warm up 测激活峰值 → 按实测切分 KV 显存 → CUDA Graph 捕获 → 多卡共享内存等待。

显存公式：`number_kv_blocks = floor((总显存 × utilization − 已占用 − 激活峰值) / 单块字节数)`。
实例：Qwen3-0.6B 单卡 BF16，单块 = 2（K/V）× 28 层 × 256 词 × 8 个 KV 头 × 128 × 2 字节 = **28 MiB**，每词 112 KiB，8 GiB 显存约放 36 块、9200 词。

**CUDA Graph 只录 decode**（prefill 每步长度都在变），按最大批 512 预分配静态缓冲，录 1、2、4、8……以及 16 到 512 每隔 16 一档，共 **36 档**。三个关键细节：只录到 hidden state（LM head 和采样留在图外）；进图前先正常跑一遍把编译和首次 attention 跑完；循环从 512 **倒序**捕获，最大图的中间内存池给后面 35 张小图共用。

补齐位安全性：先把 slot_mapping 全填 -1 再覆盖前 N 项，补齐位写 KV 时直接 return；context_lens 清零后再覆盖，补齐位不读任何历史。

**一处边界隐患**：若把 `max_num_seqs` 设成 100 之类小于 512 且非 16 倍数的值，最大档位只有 96，实际 batch 落入 97~100 时 `next()` 查档位会直接抛异常。

## 性能对比（作者实测）

笔记本 RTX 4070 8G，Qwen3-0.6B，256 条请求、输入输出各 100~1024 词随机，开启 CUDA Graph 并设 ignore_eos，两边总输出严格同为 133,966 词：

| 引擎 | 耗时 | 吞吐 |
| --- | --- | --- |
| VLLM | 98.37 s | 1361.84 tok/s |
| nano-vllm | 93.41 s | **1434.13 tok/s**（+5%） |

口径要看清：分母包含所有 prefill 时间，测的是端到端输出吞吐而非纯 decode 吞吐。**客观结论：1200 行实现了核心四大机制，单卡小模型一线批量场景达到 VLLM 同等水平，但不能外推到大模型、长上下文在线混批或量化场景。**

## 留白与下一章

权重和每块 28MB 的 KV cache 仍然存着 16 比特浮点数——怎样在不明显掉点的前提下压到 8 比特甚至 4 比特，让显存再省一半、带宽再翻倍？下一章讲量化。
