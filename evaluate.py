"""Offline generation and session evaluation. Never substitutes a stored value for a model hit."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from data import load_data, require, sessions, MIX
from model import MemoryModel, INTENTS, FLAGS, parse_target, RECALL
from memory import Session
from train import digest, restore_weights, VERSION


def load_checkpoint(base, weights):
    spec = json.loads(weights.with_name("run.json").read_text(encoding="utf8"))
    require(spec["version"] == VERSION and spec["base"] ==
            {p.name: digest(p) for p in base.iterdir()
             if p.suffix in (".safetensors", ".json", ".jinja") and p.is_file()}, "版本或基座不符")
    model = MemoryModel(base, torch.device("cuda"), checkpointing=False)
    restore_weights(model, load_file(str(weights)))
    return model.eval()


class Metrics:
    def __init__(self):
        self.n, self.ok = Counter(), Counter()

    def add(self, key, correct):
        self.n[key] += 1
        self.ok[key] += int(correct)

    def report(self):
        return {k: {"correct": self.ok[k], "n": n, "rate": round(self.ok[k]/n, 6)}
                for k, n in self.n.items()}


def replay(model, row, metrics):
    session = Session(model, row["id"], "evaluation")
    success = True
    for i, t in enumerate(row["turns"]):
        try:
            now = t.get('at', i*60)
            if t["kind"] == "write":
                result = session.write(t['text'], now, session.revision, event_id=t.get('event_id'),
                                       mentioned_at=t.get('mentioned_at'))
                metrics.add("write_review", result.get("status") == "review")
                metrics.add('write_denied', result['status'] in ('rejected', 'partial'))
                metrics.add('capacity_eviction', bool(result.get('evicted')))
                continue
            target, value = t["address"], t["value"]
            session.advance(now)
            addresses = model.parse("read", t["text"])
            matched = addresses == [target]
            response = None
            if isinstance(addresses, list) and len(addresses) == 1:
                response = session.read(addresses[0], now, t['text'], event_id=t.get('event_id'),
                                        confirm=matched)
                metrics.add('decode_rejection', response.get('reason') == 'decode_mismatch')
                if response['status'] == 'hit':
                    matched = response['address'] == tuple(target)
                    metrics.add('verified_reinforcement', response['reinforced'])
            record = session.entries.get(tuple(target))
            state = session.matches(target, value) if record else value is None
            metrics.add("state_correct", state)
            if value is None:
                correct = matched and state and response['status'] != 'hit'
                metrics.add("unknown_correct", correct)
            else:
                metrics.add('valid_version_retained', state)
                correct = matched and state and response.get('decoded') == value
                metrics.add("known_raw_correct", correct)
            metrics.add("joint_query", correct)
            success &= correct
        except (ValueError, TypeError, KeyError, AttributeError):
            metrics.add("invalid_turn", True)
            if t["kind"] == "ask":
                metrics.add("joint_query", False)
            success = False
    metrics.add("all_queries_in_session", success)


@torch.inference_mode()
def measure(model, groups, stage, limit=0, replay_rows=()):
    m = Metrics()
    for kind in MIX[stage]:
        for row in groups[kind][:limit or None]:
            if kind == "key":
                s = model.address_scores(row)
                m.add("key_strict_top1", (s[0] > s[1:].max()).item())
            elif kind in ("write", "read"):
                try:
                    result = model.parse(kind, row["input"])
                    m.add(kind+"_json_list", isinstance(result, list))
                except ValueError:
                    result = None
                    m.add(kind+"_json_list", False)
                m.add(kind+"_exact", result == parse_target(row))
                for c in row.get("candidates", []):
                    _, logits = model.classify(c)
                    m.add("intent", INTENTS[logits[:11].argmax().item()] == c["intent"])
                    for i, flag in enumerate(FLAGS):
                        m.add(flag, bool(logits[11+i].item() >= 0) == c[flag])
            else:
                slots = model.encode_value(row)
                raw = model.decode(slots, row.get("question", RECALL))
                hit = raw == row.get("answer", row["value"])
                m.add(kind+"_raw_em", hit)
                if row["exact"]:
                    m.add(kind+"_precise_em", hit)
                m.add(kind+"_slots_"+str(len(slots)), hit)
    for row in replay_rows:
        replay(model, row, m)
    return m.report()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--replay", type=Path)
    p.add_argument("--report", type=Path)
    p.add_argument("--limit", type=int, default=0, help="每类最多取多少行，0 表示全部")
    args = p.parse_args()
    require(args.limit >= 0, "limit 须非负")
    model = load_checkpoint(args.model, args.weights)
    groups = load_data(args.data, model.tokenizer)
    stage = json.loads(args.weights.with_name("run.json").read_text(encoding="utf8"))["stage"]
    rows = list(sessions(args.replay))[:args.limit or None] if args.replay else []
    report = json.dumps({"weights_sha256": digest(args.weights), "data_sha256": digest(args.data),
                         "limit": args.limit, "metrics": measure(model, groups, stage, args.limit, rows)}, indent=2)
    if args.report:
        args.report.write_text(report, encoding="utf8")
    print(report)
