# 第二章 推理引擎核心技术：现代 LLM 推理引擎如何把浪费的显存抠回来

- 来源：抖音 @小笨刀客
- 链接：https://v.douyin.com/uhjQXuJAUnM/
- 时长：43:11｜转写字数：12431
- 文风：逐章讲解式，面向已懂 transformer 基础的读者，大量贴 VLLM 源码

## 一句话主旨

推理引擎的性能问题几乎都能归到两个物理约束上——**prefill 是 compute bound，decode 是 memory bound**。本章的五项核心技术，全是围绕这两个约束在抠浪费：抠显存浪费、抠 GPU 空转、抠重复计算、抠调度尖刺、抠 kernel 启动开销。

## 开篇的引子

80G 显存塞进模型权重后，剩下的全留给 KV cache。但 VLLM 论文实测：为 KV 预留的显存里，真正装着有效数据的只有 **20%~38%**，六到八成是空着、碎着的。第一章的问题就是这个浪费从哪来。

## 五项技术

### 1. PagedAttention —— 管显存怎么放

- 碎片根源是两条约束叠加：**必须连续** + **必须按最大长度预留**
- 连续分配的两个病：内部碎片（按 2048 预留只用了 100，剩 1900 格锁死）、外部碎片（空隙总和够但拼不出一段连续空间，新请求只能排队）
- 解法照搬操作系统的虚拟内存分页：KV 切成固定大小的 **KV block**（VLLM 常用 block size = 16），逻辑连续、物理离散，中间靠 **block table**（页表）翻译
- 效果：内部碎片最多浪费一个块；外部碎片消失；同样 64 槽位，连续预留产生 27 格内部碎片 + 24 格空洞，分页后只浪费 5 格
- 省下的显存变成更多并发 → decode 是 memory bound，权重搬一次服务越多请求越划算 → 最终兑现成吞吐
- 算子侧代价：attention kernel 必须查表做地址重算（物理块号 × 块跨度 + 块内偏移），这是**算子与内存布局的协同设计**，不只是显存管理技巧
- 共享与写时复制（copy-on-write）：引用计数 + 分叉时复制，和 Linux fork 后父子进程共享内存页如出一辙
- 显存不够时**抢占（preemption）**：交换出（swap，KV 拷到 CPU 内存）或重计算（recompute，丢弃 KV 重新 prefill，VLLM 一直走重计算）

### 2. Continuous Batching —— 管请求怎么调度

- static batching 反例：一批 8 个请求等最长的那个跑完，4000 个槽位里只有 850 个在干活，约 **79% 空转**
- 解法是把调度粒度从"一整批"细化到"一个 iteration"（iteration-level scheduling）：每生成一个 token 就重新调度，谁结束谁立刻下车、新请求立刻补位
- 出处是 Orca 论文，GPT-3 175B 上相同延迟下吞吐是 FasterTransformer 的 **36.9 倍**（含其他优化，且依赖负载）
- 能随退随补的前提，正是 PagedAttention 提供的细粒度块分配——两项技术相辅相成
- VLLM 源码：`Scheduler` 类维护 `running` / `waiting` 两组状态，`schedule()` 先满足 running（有 token 预算就分配，申请不到就挑受害者抢占），**只有预算还有富余且没发生抢占**才从 waiting 拉新请求，避免新请求插队造成老请求饥饿

### 3. Prefix Caching —— 管共享前缀怎么复用

- 依据是 attention 的因果性：token 的 K/V 只取决于它自己和它前面的 token，所以相同前缀的 KV 数学上完全等价
- PagedAttention 的块共享是**空间维度**（同时存在的请求之间），prefix cache 把它延伸到**时间维度**
- VLLM 的 automatic prefix caching 靠**块哈希**：父块哈希 + 本块 token 序列 + 额外标识（LoRA ID、多模态哈希、cache salt），一环扣一环，第 K 块哈希相同就意味着前 K 块 token 全同 → 前缀匹配压缩成一次 O(1) 查表
- 没写满的尾块不参与哈希，所以命中总是块对齐
- 收益主要在 **TTFT**（首 token 时间）；官方数据是即使命中率 0，吞吐下降也不到 1%，所以 V1 默认开启
- 淘汰策略 = 引用计数 + LRU：引用计数 > 0 受保护，释放后内容与哈希先保留，显存吃紧才按 LRU 回收（逆序释放，越靠后越个性化，越先淘汰）
- 局限：**匹配是块对齐的、线性的**。多轮对话、树状采样里共享关系其实是棵树 → SGLang 的 **RadixAttention** 用压缩前缀树管理，按 LRU 淘汰叶子、保住祖先公共前缀，还能做 cache-aware scheduling，在结构化程序负载上报告最高 **6.4 倍**吞吐
- 工程含义：**公共内容前置**。固定指令和示例放最前面，变化的用户输入放最后；多租户要用 cache salt 做隔离，防止跨租户命中泄露信息

### 4. Chunked Prefill —— 管长 prompt 怎么不卡住别人

- 问题：4000 token 的长 prefill 和一批 decode 塞进同一步，这一步耗时约为纯 decode 的 **9 倍**，同批所有 decode 请求都得等 → TPOT 尖刺、P99 抖动
- 解法：不要求长 prefill 一步做完，切成 chunk 分散到多步（4000 token 按 512 切 = 7 个满块 + 1 个 416 尾块），每步耗时降到约 2 倍
- 代价：长请求 TTFT 晚约 7 个 decode step，用少量 TTFT 换整批平稳出字，在线服务通常划算
- 关键抽象是**token 预算**：不管 prefill 还是 decode，对 GPU 都是"处理若干 token 的前向计算"，调度器给每步设预算，先装 decode，剩下的分给 prefill chunk，切多大 = min(剩余需求, 剩余预算)
- V1 取消了 prefill/decode 的二分调度，决策就是一张字典：请求 ID → 这一步处理的 token 数。chunked prefill、prefix cache、投机解码都只是这个数取不同值
- 相关参数：`max_num_batched_tokens`（最核心，官方建议 2048 左右）、`max_num_seqs`、`long_prefill_token_threshold`

### 5. Attention 后端与图优化 —— 管每一次前向计算怎么跑得更快

- decode 的两重等待：**等数据**（靠批处理和量化缓解）、**等指令**（靠图优化解决）。decode 每步只处理很少 token，kernel 只算几微秒，CPU 发射它的时间比 GPU 执行还长
- 可插拔 attention 后端：FlashAttention（FA2/FA3/FA4）、FlashMLA（面向 DeepSeek 的 MLA 结构）、Triton 兜底实现，数学等价，区别在访存模式、并行策略、硬件适配
- 变长接口把混合批次里所有请求的 query 拼成一条长序列 + 起止偏移，一次 kernel 调用算完——软件层统一调度器 + kernel 层混合批次支持，两者配套才能落地
- **CUDA Graph**：把固定序列的 GPU 操作录成图，一次提交重放，成百上千次启动压缩成一次。前提是形状固定，所以 VLLM 为一组预设 batch size 分别录图（1~24 逐一，然后 8 递增到 248，256~512 每 16 一个），实际 batch 向上 padding，超出最大捕获尺寸才退回逐个启动
- 矛盾：CUDA Graph 要形状固定，attention 却涉及变长 KV 和复杂掩码 → VLLM 的巧解是**在 attention 处切图**：attention 注册成自定义算子当黑盒，attention 之外的 LayerNorm/GELU/激活/残差用 CUDA Graph 捕获。因为 transformer 是同构层堆叠，只会得到三种子图（首层、中间重复层、末层）
- torch.compile 进一步做算子融合减少 kernel 数量，V1 默认开启，服务前编译完成
- 代价：启动变慢、多个 batch size 的图占显存、不好调试（排查时可临时 `--enforce-eager`，定位完必须去掉）

## 收尾：跟一个请求串起来

请求到达 → 先查前缀缓存，命中的块直接复用 → 没命中的部分在预算里切成 chunk，和别人的 decode 掺在同一步 → KV 存在按需分配的物理块里靠块表定位 → 每步调度器让结束的请求退出、新请求补位 → 前向时后端一次 kernel 算完混合批次，纯 decode 的部分整部用 CUDA Graph 重放 → 生成结束，块被释放但内容和哈希留着等下个相同前缀的请求。

**五项技术层层相扣，构成现代推理引擎的高性能底座。** 下一章据讲述者说会拿 VLLM 源码再走一遍。
