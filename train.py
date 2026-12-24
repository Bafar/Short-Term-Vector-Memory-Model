import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

from safetensors.torch import load_file, save_file
import torch

from data import MIX, Stream, load_data, require, sessions
from model import MemoryModel
from transformers import AutoTokenizer


VERSION = "Short-Term-Vector-Memory-2B-v2.0"
BUDGET = {1: 3000, 2: 3200, 3: 2100}
RATES = {1: (1e-4, 3e-4), 2: (8e-5, 2e-4), 3: (3e-5, 1e-4)}


def args_from_cli():
    parser = argparse.ArgumentParser(description=VERSION)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--valid", type=Path)
    parser.add_argument("--strict", action="store_true", help="核对正式数据各项配额")
    parser.add_argument("--test", type=Path, help="仅供 --check-data 隔离检查")
    parser.add_argument("--stage", type=int, choices=BUDGET, default=1)
    parser.add_argument("--out", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--init", type=Path, help="上一阶段导出的 safetensors")
    source.add_argument("--resume", action="store_true", help="恢复当前阶段 latest.pt")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--accum", type=int, default=16)
    parser.add_argument("--interval", type=int, default=200)
    parser.add_argument("--eval-per-task", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check-data", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--stop-after", type=int, help="到达指定全局步后保存并暂停")
    args = parser.parse_args()
    if not args.check_data and (not args.model or not args.out):
        parser.error("训练需要 --model 和 --out")
    if not args.smoke and not args.check_data:
        if args.stage > 1 and not (args.init or args.resume):
            parser.error("阶段 2/3 需要 --init 或 --resume")
        if not args.valid:
            parser.error("正式训练需要 --valid")
    for number in (args.accum, args.interval, args.steps, args.eval_per_task, args.stop_after):
        if number is not None and number < 1:
            parser.error("步数和批量参数应为正数")
    return args


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_checkpoint(output, model, optimizer, stream, spec, step, best, stale, improved):
    weights = {name: param.detach().cpu().contiguous()
               for name, param in model.named_parameters() if param.requires_grad}
    weights["rho"] = model.rho.detach().cpu()
    state = {
        "spec": spec, "step": step, "weights": weights, "optimizer": optimizer.state_dict(),
        "pending": stream.pending, "random": stream.rng.getstate(),
        "cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(),
        "best": best, "stale": stale,
    }
    temp = output / "state.tmp"
    torch.save(state, temp)
    if improved:
        save_file(weights, str(output / "best.tmp"), metadata={"version": VERSION})
        os.replace(output / "best.tmp", output / "best.safetensors")
    os.replace(temp, output / "latest.pt")


def restore_weights(model, weights):
    params = {name: param for name, param in model.named_parameters() if param.requires_grad}
    params["rho"] = model.rho
    require(params.keys() == weights.keys(), "归档参数与模型结构不匹配")
    with torch.no_grad():
        for name, param in params.items():
            require(param.shape == weights[name].shape, f"{name} 形状错误")
            param.copy_(weights[name])


def set_rates(optimizer, step, total, stage):
    warmup = max(1, math.ceil(0.05 * total))
    if step <= warmup:
        factor = step / warmup
    else:
        progress = (step - warmup) / (total - warmup)
        factor = 0.55 + 0.45 * math.cos(math.pi * progress)
    adapter, heads = RATES[stage]
    for group, rate in zip(optimizer.param_groups, (adapter, heads, heads), strict=True):
        group["lr"] = rate * factor


@torch.no_grad()
def evaluate(model, groups, stage, limit):
    model.eval()
    losses = {}
    for task in MIX[stage]:
        rows = groups[task]
        sample = [rows[i*len(rows)//min(len(rows), limit)] for i in range(min(len(rows), limit))]
        losses[task] = torch.stack([model(row) for row in sample]).mean().item()
    model.train()
    score = sum(MIX[stage][task] * loss for task, loss in losses.items())
    require(math.isfinite(score), "验证损失异常")
    return score, losses


def smoke_test(model, groups, output):
    model.train()
    optimizer = torch.optim.AdamW(model.optimizer_groups(), lr=1e-5)
    for kind, rows in groups.items():
        for row in rows[:2]:
            loss = model(row)
            require(torch.isfinite(loss).item(), f"{kind} 损失非有限值")
            loss.backward()
            print(kind, round(loss.item(), 5), flush=True)
    for name, param in model.named_parameters():
        if param.requires_grad:
            require(param.grad is not None and torch.isfinite(param.grad).all().item(),
                    f"{name} 梯度缺失或非有限值")
        else:
            require(param.grad is None, f"{name} 基座未冻结")
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    save_checkpoint(output, model, optimizer, Stream(groups, 3, 42), {"smoke": True}, 1, 0, 0, True)
    model.eval()
    with torch.no_grad():
        row = groups["ae"][0]
        before = model.encode_value(row)
        model.value.weight.zero_()
        restore_weights(model, load_file(str(output / "best.safetensors")))
        torch.testing.assert_close(model.encode_value(row), before)
        addr = groups["key"][0]["positive"]
        assert model.address_key(addr).shape == (256,)
        from memory import Session
        bank = Session(model, "smoke", VERSION)
        op = dict(groups["write"][0]["target"][0], intent="NEW",
                  evidence=groups["write"][0]["candidates"][0]["evidence"])
        op['task_dependency'] = True
        result = bank.commit([op], 1, 0)
        require(bool(result['changed']), '冒烟测试事实未通过准入')
        bank.save(output / "session.pt")
        other = Session(model, "smoke", VERSION)
        other.restore(output / "session.pt", now=1)
        saved = next(iter(other.entries.values()))
        torch.testing.assert_close(saved.slots, model.encode_value(op).cpu())
        print("session reload OK", flush=True)
        model.generate_text(model.prompt("测试", before), 3)
        model.generate_text(model.prompt("测试"), 3, True)
        print("slots:", [len(model.encode_value(r)) for r in groups["ae"][:2]])
    print("smoke OK: forward, backward, optimizer, adapter reload")


def train(args, model, train_data, valid_data):
    stage = args.stage
    total = args.steps or BUDGET[stage]
    if stage == 1:
        total = min(total, math.ceil(len(train_data["ae"]) * 2 / args.accum))
    spec = {
        "version": VERSION, "stage": stage, "steps": total, "accum": args.accum,
        "interval": args.interval, "eval_per_task": args.eval_per_task, "seed": args.seed,
        "train": digest(args.train), "valid": digest(args.valid),
        "base": {path.name: digest(path) for path in sorted(args.model.iterdir())
                 if path.suffix in (".safetensors", ".json", ".jinja") and path.is_file()},
    }
    stream = Stream(train_data, stage, args.seed)
    optimizer = torch.optim.AdamW(model.optimizer_groups(), betas=(0.9, 0.95), eps=1e-8)
    start, best, stale = 0, math.inf, 0
    if args.resume:
        state = torch.load(args.out / "latest.pt", map_location="cpu", weights_only=True)
        require(spec == state["spec"], "基座、数据或训练配置与检查点不一致")
        restore_weights(model, state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        stream.pending = state["pending"]
        stream.rng.setstate(state["random"])
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["cuda"])
        start, best, stale = state["step"], state["best"], state["stale"]
        del state
    else:
        if args.init:
            previous = json.loads((args.init.parent / "run.json").read_text(encoding="utf-8"))
            require(previous["version"] == VERSION and previous["base"] == spec["base"]
                    and previous["stage"] == stage - 1
                    and previous["train"] == spec["train"] and previous["valid"] == spec["valid"],
                    "上一阶段、数据或基座不匹配")
            restore_weights(model, load_file(str(args.init)))
        (args.out / "run.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    print(f"stage={stage} completed={start}/{total} best_loss={best}", flush=True)
    if (stale >= 3 and start >= math.ceil(0.8*total)) or start >= total:
        return
    model.train()
    for step in range(start + 1, total + 1):
        started = time.monotonic()
        set_rates(optimizer, step, total, stage)
        optimizer.zero_grad(set_to_none=True)
        count = args.accum
        if stage == 1:
            count = min(count, 2 * len(train_data["ae"]) - (step - 1) * args.accum)
        running = torch.zeros((), device=model.markers.device)
        for _ in range(count):
            loss = model(stream.next_row()) / count
            running += loss.detach()
            loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        require(torch.isfinite(running).item(), "训练损失异常")
        optimizer.step()
        torch.cuda.synchronize()
        metrics = {"step": step, "loss": running.item(), "grad_norm": norm.item(),
                   "seconds": round(time.monotonic() - started, 3),
                   "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3)}
        pause = args.stop_after is not None and step >= args.stop_after
        evaluate_now = step % args.interval == 0 or step == total
        improved = False
        if evaluate_now:
            score, breakdown = evaluate(model, valid_data, stage, args.eval_per_task)
            improved = score < best
            best = min(best, score)
            stale = 0 if improved else stale + 1
            metrics.update(valid=breakdown, score=score, best=best)
        if evaluate_now or pause:
            save_checkpoint(args.out, model, optimizer, stream, spec, step, best, stale, improved)
        message = json.dumps(metrics)
        print(message, flush=True)
        with (args.out / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(message + "\n")
        if (stale >= 3 and step >= math.ceil(0.8*total)) or pause:
            break


def main():
    args = args_from_cli()
    require(not args.test or args.check_data, "测试集仅在预检使用")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True) if args.model else None
    if tokenizer is None:
        print("仅检查结构，未传 --model，未检查 token 长度")
    registry = {}
    train_data = load_data(args.train, tokenizer, registry)
    valid_data = load_data(args.valid, tokenizer, registry) if args.valid else None
    test_data = load_data(args.test, tokenizer, registry) if args.test else None
    tokenizer_checked = tokenizer is not None
    del registry, tokenizer
    if args.valid:
        require(digest(args.train) != digest(args.valid), "训练与验证数据相同")
    for data in (train_data, valid_data, test_data):
        if data is None:
            continue
        print({kind: len(rows) for kind, rows in data.items()}, flush=True)
        missing = set(MIX[3 if args.smoke else args.stage]) - data.keys()
        require(not missing, f"缺少任务 {missing}")
    if args.strict:
        require(tokenizer_checked and valid_data is not None and (not args.check_data or test_data),
                "正式预检需要 --model、--valid 和 --test")
        for part, divisor in [(train_data, 1), (valid_data, 20), (test_data, 20)]:
            if part is None:
                continue
            for kind, n in dict(ae=24000, key=12000, write=16000, read=8000, qa=12000).items():
                require(len(part[kind]) == n // divisor, f"{kind} 数量不满足正式配额")
            from model import INTENTS
            require({c["intent"] for r in part["write"] for c in r["candidates"]} == set(INTENTS),
                    "正式数据须覆盖 11 类写入意图")
        if args.check_data:
            seen = set()
            for split in ("valid", "test"):
                path = args.train.parent / f"replay_{split}.jsonl"
                if path.exists():
                    count = sum(1 for _ in sessions(path, seen))
                    require(count == 100, f"{path} 回放数量应为 100")
                else:
                    print(f"未提供 {path}，可训练，尚不能完成多轮验收")
    if args.check_data:
        return
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "需要支持 BF16 的 CUDA GPU")
    args.out.mkdir(parents=True, exist_ok=True)
    require(args.resume or not any(args.out.iterdir()), "输出目录已有文件，请换目录或使用 --resume")
    require(not (args.smoke and args.resume), "冒烟检查请使用新目录")
    torch.manual_seed(args.seed)
    model = MemoryModel(args.model, torch.device("cuda"))
    if args.smoke:
        smoke_test(model, train_data, args.out)
    else:
        train(args, model, train_data, valid_data)


if __name__ == "__main__":
    main()
