from contextlib import contextmanager
from contextvars import ContextVar
from itertools import chain
import json
from torch.utils.checkpoint import checkpoint

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration


INTENTS = (
    "NEW", "CHANGE", "CORRECT", "APPEND", "RETRACT", "PROPOSAL",
    "REPEAT", "UNCERTAIN", "EMPTY", "FUTURE", "COMPLEX",
)
FLAGS = ("explicit_reuse", "task_dependency")
EXACT = {"编号", "路径", "金额", "电话", "手机号", "精确时间", "识别码", "预约号", "邮箱", "交付日期", "验收日期", "日期", "型号", "数量"}
EXACT.update({'开发语言', '字数要求', '技术组件', '运行环境', '使用软件', '输出格式', '重量', '尺寸', '预算额度'})
RECALL = "逐字复述记录内容。"
VALUE_LIMIT = 32
PARSE_LIMIT = {"read": 128, "write": 384}


def slot_count(tokens, exact):
    if not 1 <= tokens <= VALUE_LIMIT:
        raise ValueError("记忆值长度越界")
    stride = 2 if exact else 4
    return min(8, (tokens + stride - 1) // stride)


def parse_prompt(mode, text):
    return ("查询地址" if mode == "read" else "写入操作") + "，只输出JSON。\n" + text


def chat(tokenizer, text):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False)


def parse_target(row):
    # The classifier must see the same span at training and inference.
    if row["mode"] == "read":
        return row["target"]
    return [dict(op, evidence=candidate["evidence"])
            for op, candidate in zip(row["target"], row["candidates"])]


ADAPTER_ACTIVE = ContextVar("adapter_active", default=True)


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


@contextmanager
def use_adapter(active):
    token = ADAPTER_ACTIVE.set(active)
    try:
        yield
    finally:
        ADAPTER_ACTIVE.reset(token)


def checkpoint_context():
    active = ADAPTER_ACTIVE.get()
    return use_adapter(active), use_adapter(active)


class LoRALinear(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, 32, bias=False)
        self.up = nn.Linear(32, base.out_features, bias=False)
        self.dropout = nn.Dropout(0.05)
        nn.init.zeros_(self.up.weight)

    def forward(self, inputs):
        result = self.base(inputs)
        if ADAPTER_ACTIVE.get():
            delta = self.up(self.down(self.dropout(inputs.float())))
            result = result + 2.0 * delta.to(result.dtype)
        return result


class MemoryModel(nn.Module):
    def __init__(self, path, device, checkpointing=True):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.stop = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        base, info = Qwen3_5ForConditionalGeneration.from_pretrained(
            path, dtype=torch.bfloat16, local_files_only=True,
            attn_implementation="sdpa", output_loading_info=True,
        )
        missing = [name for name in info["missing_keys"] if "language_model" in name]
        if missing or info.get("mismatched_keys"):
            raise ValueError(f"基座权重不完整: {missing[:3]}, {info.get('mismatched_keys')}")
        self.text = base.model.language_model
        del base
        self.text.requires_grad_(False)
        self.text.to(dtype=self.dtype)
        width = self.text.config.hidden_size
        if width != 2048 or not self.text.config.tie_word_embeddings:
            raise ValueError("需要共享词嵌入的 Qwen3.5-2B")
        self.adapters = []
        for layer in self.text.layers:
            if hasattr(layer, "linear_attn"):
                attention = layer.linear_attn
                targets = ("in_proj_qkv", "out_proj")
            else:
                attention = layer.self_attn
                targets = ("q_proj", "k_proj", "v_proj", "o_proj")
            for name in targets:
                module = LoRALinear(getattr(attention, name))
                setattr(attention, name, module)
                self.adapters.append(module)
        if checkpointing:
            self.text.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={
                    "use_reentrant": False, "context_fn": checkpoint_context,
                }
            )
        weights = self.text.embed_tokens.weight
        self.register_buffer("rho", torch.cat([
            part.float().square().mean(-1).sqrt() for part in weights.split(4096)
        ]).median())
        indices = torch.randperm(weights.size(0))[:9]
        self.markers = nn.Parameter(weights[indices].float().clone())
        self.key = nn.Linear(width, 256, bias=False)
        self.operation = nn.Linear(width, 13, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.reduce = nn.Linear(width, 768, bias=False)
        self.expand = nn.Linear(768, width, bias=False)
        for module in (self.key, self.operation, self.reduce):
            nn.init.xavier_uniform_(module.weight)
        nn.init.eye_(self.value.weight)
        nn.init.zeros_(self.expand.weight)
        count = sum(param.numel() for param in self.parameters() if param.requires_grad)
        if len(self.adapters) != 60 or count != 17_936_384:
            raise ValueError(f"LoRA 模块数 {len(self.adapters)}, 可训练参数 {count}")
        self.to(device)

    def optimizer_groups(self):
        adapter = list(chain.from_iterable(
            (layer.down.weight, layer.up.weight) for layer in self.adapters
        ))
        excluded = {id(param) for param in adapter + [self.markers]}
        heads = [param for param in self.parameters()
                 if param.requires_grad and id(param) not in excluded]
        return [
            {"params": adapter, "weight_decay": 0.01},
            {"params": heads, "weight_decay": 0.01},
            {"params": [self.markers], "weight_decay": 0.0},
        ]

    def ids(self, text, limit):
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        if not tokens or len(tokens) > limit:
            raise ValueError(f"文本长度 {len(tokens)} 超出 1..{limit}，请检查分段")
        return torch.tensor(tokens, device=self.markers.device)

    def embed(self, text, limit=1024):
        return self.text.embed_tokens(self.ids(text, limit))

    def hidden(self, sequence, active=True):
        with use_adapter(active):
            return self.text(
                inputs_embeds=sequence.unsqueeze(0), use_cache=False,
            ).last_hidden_state[0]

    def address_prefix(self, address):
        return torch.cat([
            self.embed("地址\n" + compact(address), 96),
            self.markers[:1].to(self.dtype),
        ])

    def project_key(self, hidden):
        return F.normalize(self.key(hidden.float()), dim=-1, eps=1e-6)

    def encode_value(self, row, *, minimum_slots=1):
        content = self.embed(row["value"], VALUE_LIMIT)
        exact = row.get("exact", False) or row.get("address", ["", "", ""])[1] in EXACT
        if not 1 <= minimum_slots <= 8:
            raise ValueError('内容槽数量越界')
        slots = max(minimum_slots, slot_count(len(content), exact))
        state = self.hidden(torch.cat([content, self.markers[1:slots+1].to(self.dtype)]))[-slots:].float()
        residual = self.expand(F.silu(self.reduce(F.rms_norm(state, (2048,), eps=1e-6))))
        projected = F.rms_norm(self.value(state) + residual, (2048,), eps=1e-6)
        return (self.rho * projected).to(torch.bfloat16)

    def address_key(self, address):
        return self.project_key(self.hidden(self.address_prefix(address))[-1])

    def classify(self, row):
        prefix = self.address_prefix(row["address"])
        evidence = self.embed("\n用户证据\n" + row["evidence"] + "\n判定\n")
        sequence = torch.cat([prefix, evidence])
        if len(sequence) > 1024:
            raise ValueError("判定输入超过 1024 token")
        hidden = self.hidden(sequence)
        return self.project_key(hidden[len(prefix)-1]), self.operation(hidden[-1].float())

    def prompt(self, text, memory=None):
        prompt = chat(self.tokenizer, text)
        if memory is None:
            return self.embed(prompt)
        return torch.cat([self.embed("记录内容\n"), memory.to(self.dtype), self.embed(prompt)])

    def target_loss(self, prefix, answer, limit, active):
        tokens = self.ids(answer, limit - 1)
        target = F.pad(tokens, (0, 1), value=self.stop)
        sequence = torch.cat([prefix, self.text.embed_tokens(tokens)])
        hidden = self.hidden(sequence, active)[-len(target):]
        def segment(h, labels):
            logits = F.linear(h, self.text.embed_tokens.weight)
            return F.cross_entropy(logits.float(), labels, reduction="sum")
        # Avoid retaining a full 248k-wide FP32 logits tensor for long JSON.
        if len(target) <= 32:
            return segment(hidden, target) / len(target)
        parts = []
        for h, labels in zip(hidden.split(32), target.split(32), strict=True):
            parts.append(checkpoint(segment, h, labels, use_reentrant=False)
                         if self.training else segment(h, labels))
        return torch.stack(parts).sum() / len(target)

    @torch.inference_mode()
    def generate_text(self, prefix, limit, active=False):
        if self.training:
            raise RuntimeError("调用 eval() 后再生成")
        ids, cache = [], None
        with use_adapter(active):
            for _ in range(limit):
                result = self.text(inputs_embeds=prefix.unsqueeze(0),
                                   past_key_values=cache, use_cache=True)
                cache = result.past_key_values
                logits = F.linear(result.last_hidden_state[0, -1], self.text.embed_tokens.weight)
                token = logits.argmax().view(1)
                index = token.item()
                if index == self.stop:
                    return self.tokenizer.decode(ids, clean_up_tokenization_spaces=False)
                ids.append(index)
                prefix = self.text.embed_tokens(token)
        return None  # an unterminated JSON or value is never accepted

    def parse(self, mode, text):
        raw = self.generate_text(self.prompt(parse_prompt(mode, text)), PARSE_LIMIT[mode], True)
        if raw is None:
            raise ValueError("解析未正常结束")
        from data import unique_object
        return json.loads(raw, object_pairs_hook=unique_object)

    def decode(self, memory, question=RECALL):
        return self.generate_text(self.prompt(question, memory.to(self.markers.device)), 64)

    def address_scores(self, row):
        addresses = [row["query"], row["positive"], *row["negatives"]]
        sequences = [self.address_prefix(addr) for addr in addresses]
        lengths = torch.tensor([len(seq) for seq in sequences], device=self.markers.device)
        padded = nn.utils.rnn.pad_sequence(sequences, batch_first=True)
        mask = torch.arange(padded.shape[1], device=padded.device)[None, :] < lengths[:, None]
        encoded = self.text(inputs_embeds=padded, attention_mask=mask.long(),
                            use_cache=False).last_hidden_state
        keys = self.project_key(encoded[torch.arange(len(addresses), device=padded.device), lengths - 1])
        scores = keys[1:] @ keys[0] / 0.07
        return scores

    def forward(self, row):
        task = row["task"]
        if task == "key":
            return -F.log_softmax(self.address_scores(row), dim=0)[0]
        if task == "parse":
            query = row.get("mode") == "read"
            prompt = parse_prompt(row["mode"], row["input"])
            loss = self.target_loss(self.prompt(prompt), compact(parse_target(row)),
                                    PARSE_LIMIT[row["mode"]], True)
            if not query:
                labels = []
                for candidate in row["candidates"]:
                    _, logits = self.classify(candidate)
                    intent = logits.new_tensor(INTENTS.index(candidate["intent"]), dtype=torch.long)
                    label_loss = F.cross_entropy(logits[:11], intent)
                    known = [idx for idx, flag in enumerate(FLAGS) if flag in candidate]
                    if known:
                        flags = logits.new_tensor([candidate[FLAGS[idx]] for idx in known])
                        label_loss = label_loss + 0.25 * F.binary_cross_entropy_with_logits(
                            logits[11:][known], flags)
                    labels.append(label_loss)
                loss = loss + 0.5 * torch.stack(labels).mean()
            return loss
        memory = self.encode_value(row)
        question = row["question"] if task == "qa" else RECALL
        answer = row["answer"] if task == "qa" else row["value"]
        return self.target_loss(self.prompt(question, memory), answer, 64, False)
