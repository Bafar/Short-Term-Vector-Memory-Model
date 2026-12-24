import json
import random
from collections import defaultdict
from pathlib import Path

from model import (FLAGS, INTENTS, EXACT, PARSE_LIMIT, VALUE_LIMIT, chat,
                   compact, parse_prompt, parse_target, RECALL)


MIX = {
    1: {"ae": 1.0},
    2: {"write": 1/3, "read": 1/6, "key": 0.30, "ae": 0.20},
    3: {"write": 1/6, "read": 1/12, "key": 0.15, "ae": 0.20, "qa": 0.40},
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def string(x):
    return isinstance(x, str) and bool(x.strip())


def validate_address(address, partial=False):
    require(isinstance(address, list) and len(address) == 3 and
            all(isinstance(x, str) and (partial or string(x)) for x in address),
            "地址应为三个字符串，确定的主体、属性、范围不可为空")


def validate_op(op):
    require(isinstance(op, dict) and set(op) ==
            {"subject", "attribute", "scope", "intent", "value"}, "写入操作字段错误")
    intent = op["intent"]
    require(intent in INTENTS and intent not in ("EMPTY", "COMPLEX"), "非法目标意图")
    addr = [op["subject"], op["attribute"], op["scope"]]
    validate_address(addr, intent == "UNCERTAIN")
    value = op["value"]
    require(isinstance(value, str), "操作值必须是字符串")
    if intent == "RETRACT":
        require(value == "", "撤回值须为空")
    elif intent not in ("UNCERTAIN", "PROPOSAL"):
        require(string(value), "缺少操作值")
    return addr


def check_record(row):
    require(isinstance(row, dict), "每行应是 JSON 对象")
    raw = json.dumps(row, ensure_ascii=False, allow_nan=False)
    require(not any(tag in raw for tag in ("<|", "<think>", "</think>")), "包含控制标记")
    task = row["task"]
    require(task in ("ae", "qa", "key", "parse"), "未知任务")
    if task in ("ae", "qa"):
        require(string(row["value"]) and isinstance(row["exact"], bool), "缺少值或 exact 类型错误")
        if task == "qa":
            validate_address(row["address"])
            require(all(string(row[k]) for k in ("evidence", "question", "answer")), "QA 字段为空")
            if row["exact"] or row["address"][1] in EXACT:
                require(row["exact"] and row["answer"] == row["value"], "精确回答须与值相同")
    if task == "key":
        validate_address(row["query"])
        validate_address(row["positive"])
        neg = row["negatives"]
        require(isinstance(neg, list) and len(neg) == 4, "需要 4 个负地址")
        for addr in neg:
            validate_address(addr)
            require(addr not in (row["query"], row["positive"]), "正负地址相同")
        require(len(set(map(tuple, neg))) == 4, "负地址重复")
    if task != "parse":
        return task
    mode, target = row["mode"], row["target"]
    require(mode in PARSE_LIMIT and string(row["input"]) and isinstance(target, list), "解析字段错误")
    if mode == "read":
        require(1 <= len(target) <= 4, "需要 1~4 个查询地址")
        for addr in target:
            validate_address(addr)
        require(len(set(map(tuple, target))) == len(target), "重复查询地址")
        return mode
    cs = row["candidates"]
    require(isinstance(cs, list) and 1 <= len(cs) <= 4 and len(cs) == max(1, len(target)),
            "写入目标与候选个数不符")
    seen = set()
    for i, c in enumerate(cs):
        require(isinstance(c, dict) and c["intent"] in INTENTS, "未知候选意图")
        require(string(c["evidence"]) and c["evidence"] in row["input"], "证据必须是原文子串")
        require(all(isinstance(c[f], bool) for f in FLAGS), "两个准入标志必须是布尔值")
        if not target:
            require(c["intent"] == "EMPTY" and c["address"] == ["", "", ""]
                    and not any(c[f] for f in FLAGS), "EMPTY 标注错误")
            continue
        addr = validate_op(target[i])
        require(c["address"] == addr and c["intent"] in (target[i]["intent"], "COMPLEX"),
                "候选与操作地址或意图不一致")
        require(tuple(addr) not in seen, "同轮同地址请合并成一个最终操作")
        seen.add(tuple(addr))
    return mode


def unique_object(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "重复 JSON 键")
    return result


def check_lengths(row, tokenizer):
    def length(text, limit, label):
        n = len(tokenizer.encode(text, add_special_tokens=False))
        require(1 <= n <= limit, f"{label} token 数 {n} 超出 1..{limit}")
        return n

    def addr(a):
        return length("地址\n" + compact(a), 96, "地址") + 1

    if row["task"] == "key":
        for a in [row["query"], row["positive"], *row["negatives"]]:
            addr(a)
    elif row["task"] == "parse":
        mode = row["mode"]
        length(chat(tokenizer, parse_prompt(mode, row["input"])), 1024, "解析输入")
        length(compact(parse_target(row)), PARSE_LIMIT[mode]-1, "含证据的生成目标")
        for c in row.get("candidates", []):
            length("\n用户证据\n" + c["evidence"] + "\n判定\n",
                   1024-addr(c["address"]), "候选证据")
        for item in row["target"]:
            if mode == "read":
                addr(item)
            elif item["value"]:
                length(item["value"], VALUE_LIMIT, "写入值")
    else:
        length(row["value"], VALUE_LIMIT, "值")
        if row["task"] == "qa":
            addr(row["address"])
            length(row["answer"], 63, "答案")
        length(chat(tokenizer, row.get("question", RECALL)), 1024, "提问")


def signature(row):
    if row["task"] == "parse":
        return row["mode"], row["input"].strip()
    if row["task"] == "ae":
        return "ae", row["value"]
    if row["task"] == "qa":
        return "qa", row["value"], row["question"].strip()
    return "key", tuple(row["query"])


def load_data(path, tokenizer=None, registry=None):
    groups = defaultdict(list)
    registry = {} if registry is None else registry
    with Path(path).open(encoding="utf-8-sig") as source:
        for number, line in enumerate(source, 1):
            try:
                row = json.loads(line, object_pairs_hook=unique_object)
                kind = check_record(row)
                key = signature(row)
                require(key not in registry, f"输入重复或冲突，首次位置 {registry.get(key)}")
                if tokenizer is not None:
                    check_lengths(row, tokenizer)
                registry[key] = (str(path), number)
                groups[kind].append(row)
            except (ValueError, KeyError, TypeError, AttributeError) as error:
                raise ValueError(f"{path} 第 {number} 行: {error}") from error
    require(groups, "数据为空")
    return dict(groups)


def sessions(path, seen=None):
    seen = set() if seen is None else seen
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            row = json.loads(line, object_pairs_hook=unique_object)
            sid = row["id"]
            require(isinstance(sid, str) and sid and sid not in seen, "重复或空会话")
            seen.add(sid)
            require(isinstance(row["turns"], list) and row["turns"], "空回放")
            questions = 0
            for t in row["turns"]:
                require(isinstance(t["text"], str) and t["text"].strip(), "回放缺少文本")
                if t["kind"] == "ask":
                    questions += 1
                    validate_address(t["address"])
                    require(t["value"] is None or isinstance(t["value"], str) and t["value"], "回放值无效")
                else:
                    require(t["kind"] == "write", "回放类型错误")
            require(0 < questions < len(row["turns"]), "回放需包括读写")
            yield row


class Stream:
    def __init__(self, groups, stage, seed):
        self.groups = groups
        self.weights = MIX[stage]
        self.rng = random.Random(seed)
        self.pending = {key: [] for key in self.weights}

    def next_row(self):
        kind = self.rng.choices(list(self.weights), weights=list(self.weights.values()))[0]
        indices = self.pending[kind]
        if not indices:
            indices.extend(range(len(self.groups[kind])))
            self.rng.shuffle(indices)
        return self.groups[kind][indices.pop()]
