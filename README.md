# Short-Term Vector Memory Model（STVM）

STVM 是外挂式短时向量记忆引擎：把对话中值得保留的事实编码为连续向量，在后续对话中解码、校验、更新、强化或遗忘。

## 记忆流程

```mermaid
flowchart TD
    A[自然对话] --> B[事实抽取与地址构建]
    B --> R{冲突处理}
    R -->|不确定| D[候选区]
    R -->|新增或并存| C{A-MAC 达到 0.30？}
    C -->|否| S[跳过]
    C -->|是| E[编码为连续软槽]
    R -->|明确更正| E
    R -->|重复或撤销| F
    E --> F[(最多64条正式记忆)]
    F --> G[FadeMem 强化、衰减、竞争与清退]
    H[用户问题] --> I[候选地址检索]
    I --> F
    F --> J[向量解码与标签校验]
    J --> K[返回已验证答案]
```

- **存储**：主体、属性、范围组成地址；值编码为 1～8 个 2048 维软槽。每个会话最多64条正式记忆，同一属性可保存多个内部实例。
- **准入**：A-MAC 默认阈值0.30；低价值语气词和明显问句静默跳过。
- **冲突管理**：冻结的 Qwen3.5-2B 与规则判断重复、并存、变更、纠错、撤销、忽略和不确定；后台处理，不确定内容进入最多8条、30分钟有效的候选区。
- **遗忘**：FadeMem 根据访问强化、重要度和闲置时间调整保留强度；低强度、到期或容量竞争失败的记录清退。
- **校验**：读取必须从向量重构并通过标签校验，无法还原时拒绝返回错误值。

数学定义见[`短时向量记忆管理数学推导原理`](短时向量记忆管理数学推导原理.md)。参考 [ICAE](https://arxiv.org/abs/2307.06945)、[A-MAC](https://arxiv.org/abs/2603.04549)、[FadeMem](https://arxiv.org/abs/2601.18642)。

## 模型与文件

| 组件                         | 参数量     | 用途                           |
| ---------------------------- | ----------:| ------------------------------ |
| Qwen3.5-2B（冻结）           | 约20亿     | 事实抽取、地址理解、编码和解码 |
| Qwen3-Embedding-0.6B（冻结） | 约6亿      | 语义相似度和候选检索           |
| STVM 训练增量                | 17,936,384 | LoRA、内容投影、地址键和操作头 |

`best.safetensors` 为 71.76 MB（68.44 MiB），包含 STVM 训练增量及加载所需的归一化标量。`run.json` 用于校验基座版本。Qwen 基座需自行配置。

| 模块          | 参数量         | 张量大小（MB） |
| ------------- | --------------:| --------------:|
| LoRA（秩 32） | 10,027,008     | 40.108         |
| 内容主投影    | 4,194,304      | 16.777         |
| 残差降维      | 1,572,864      | 6.291          |
| 残差升维      | 1,572,864      | 6.291          |
| 地址键投影    | 524,288        | 2.097          |
| 操作判定头    | 26,624         | 0.106          |
| 可学习标记    | 18,432         | 0.074          |
| **合计**      | **17,936,384** | **71.746**     |

## 配置基座

- [Qwen/Qwen3.5-2B](https://www.modelscope.cn/models/Qwen/Qwen3.5-2B)
- [Qwen/Qwen3-Embedding-0.6B](https://www.modelscope.cn/models/Qwen/Qwen3-Embedding-0.6B)

将它们放到 `models/Qwen3.5-2B` 和 `models/Qwen3-Embedding-0.6B`，并确保与 `run.json` 校验一致。

## 直接体验

在解压后的 `chat_release` 或克隆的仓库根目录执行。先安装适配显卡的 PyTorch，再安装其他依赖。

```bash
python -m pip install -r requirements.txt
python -X utf8 -u memory_cli.py --model models/Qwen3.5-2B --embedding models/Qwen3-Embedding-0.6B --weights best.safetensors
```

逐行输入：

```text
write
我喜欢吃火锅
我也喜欢吃烤肉
妹妹喜欢喝可乐
我的专业是软件工程
list
read
我喜欢吃什么
妹妹喜欢喝什么
write
我不喜欢吃火锅了
我的专业可能是数学
list
read
我喜欢吃什么
我的专业是什么
write
我的专业是数学
read
我的专业是什么
list
list +6h
list +12h
exit
```

预期：火锅和烤肉并存；否定火锅后只保留烤肉；“可能是数学”不立即覆盖软件工程；后续明确陈述后数学成为正式记忆；`list` 只显示当前实际保留强度这一项综合分。

- `list`：显示地址、向量重构值和综合保留分。
- `get 2`：读取第2条。
- `set 2 新值`：更正第2条并校验。
- `list +6h`：预览未来6小时衰减，不修改会话。
- `exit`：退出并清空会话。

## 自动检查

```bash
python -X utf8 check_chat.py --model models/Qwen3.5-2B --embedding models/Qwen3-Embedding-0.6B --weights best.safetensors examples/conflicts.json examples/acceptance.json
```

`conflicts.json` 检查多值并存、否定撤销、候选区和主体隔离。`acceptance.json` 检查基础读写、更新、重复和未知问题。`examples/train_example.jsonl` 提供可交给 `train.py` 的训练数据示例。
