import argparse
import os
import re
import sys
import subprocess
import time
import traceback
from pathlib import Path


def terminal_line(prompt):
    if not (sys.platform.startswith('linux') and sys.stdin.isatty()):
        return input(prompt)
    script = 'if IFS= read -e -r -p "$1" line; then printf "%s" "$line"; else exit 1; fi'
    env = dict(os.environ, LC_ALL='C.UTF-8')
    result = subprocess.run(['bash', '--noprofile', '--norc', '-c', script, 'stvm', prompt],
                            stdout=subprocess.PIPE, env=env)
    if result.returncode:
        raise EOFError
    return result.stdout.decode('utf-8')


def interact(worker, commands=None):
    session = worker.session
    from policy import HOUR, settle

    print('list +6h 预览无新交互时 6 小时后的记忆，不推进会话时间。')
    print('write 写入，read 查询，list 查看全部，get 编号 直接读，set 编号 新值 纠错，exit 退出。每行一条，回车提交。')
    print('本次会话仅保存在内存中，退出后清空。')
    mode = None
    listed = []
    while True:
        try:
            try:
                line = (terminal_line(f'{mode or "模式"}> ') if commands is None else next(commands)).strip()
                line.encode('utf-8', errors='strict')
            except UnicodeError as error:
                print(f'输入编码错误：{error}。请从客户端完整粘贴本行，或使用 --input-file 读取 UTF-8 文件。')
                continue
            if not line:
                continue
            command = line.lower()
            if command == 'exit':
                return
            if command in ('write', 'read'):
                mode = command
                continue
            listing = re.fullmatch(r'list(?: +[+]([0-9]{1,3})h)?', command)
            if command.startswith('list ') and not listing:
                print('格式：list 或 list +6h（最多 999 小时）')
                continue
            if listing or command.startswith(('get ', 'set ')):
                worker.flush()
                now = time.time()
                hours = int(listing[1] or 0) if listing else 0
                if not hours:
                    session.advance(now)
                entries = list(session.entries)
                if listing:
                    if not hours:
                        listed = [(addr, session.entries[addr].revision) for addr in entries]
                    else:
                        print(f'仅预览：无交互 +{hours}h，不改变记录或编号。')
                    if not entries:
                        print('暂无记忆。')
                    for index, addr in enumerate(entries, 1):
                        entry = session.entries[addr]
                        label = ' / '.join(addr[:3])
                        if hours:
                            entry, reason = settle(entry, now + hours * HOUR, session.policy)
                            if entry is None:
                                reasons = {'expired': '到期', 'weak': '强度过低', 'idle': '长期闲置'}
                                print(f"{index}. {label} → 预计清退：{reasons[reason]}")
                                continue
                            value = '预计保留'
                        else:
                            result = session.read(list(addr), now, confirm=False)
                            value = result.get('answer') or '校验失败'
                        print(f'{index}. {label} → {value}  | 综合分 {entry.strength:.4f}')
                else:
                    number, _, value = line[4:].strip().partition(' ')
                    if not number.isdecimal() or not 1 <= int(number) <= len(listed):
                        print('编号无效，请先 list。')
                        continue
                    addr, revision = listed[int(number) - 1]
                    if addr not in session.entries or session.entries[addr].revision != revision:
                        print('记录已改变，请重新 list。')
                        continue
                    if command.startswith('set '):
                        value = value.strip()
                        if not value:
                            print('格式：set 编号 新值')
                            continue
                        action = dict(subject=addr[0], attribute=addr[1], scope=addr[2], intent='CORRECT',
                                      value=value, exact=True, evidence=line, mentioned_at=now)
                        if len(addr) == 4:
                            action['_instance'] = addr[3]
                        result = session.commit([action], now, session.revision, atomic=True)
                        if result.get('verified'):
                            session.recent = [addr]
                            print(f"已核验：{' / '.join(addr[:3])} → {result['verified'][0]}")
                        else:
                            print(result.get('reason', '未提交'))
                        continue
                    result = session.read(list(addr), now)
                    print(f"{' / '.join(addr[:3])} → {result.get('answer') or '校验失败'}")
                continue
            if mode is None:
                print('请先输入 write 或 read。')
            elif mode == 'write':
                worker.submit(line)
            else:
                for result in worker.ask(line):
                    if result['status'] == 'hit':
                        print(f"命中 [{' / '.join(result['address'][:3])}] {result['answer']}")
                    else:
                        print('没有可靠的记忆。')
        except (EOFError, StopIteration, KeyboardInterrupt):
            print()
            return
        except UnicodeError:
            print('处理本轮时出现编码异常，具体位置见下方调用栈。', flush=True)
            traceback.print_exc()
        except ValueError as error:
            print(f'本轮未完成：{error}')


def main():
    root = Path(__file__).resolve().parent
    server_layout = (root / 'project' / 'evaluate.py').is_file()
    parser = argparse.ArgumentParser(description='STVM 交互式记忆读写')
    parser.add_argument('--input-file', type=Path, help='先执行 UTF-8 文件中的命令，再继续交互')
    parser.add_argument('--model', type=Path, default=root / 'models/Qwen3.5-2B')
    parser.add_argument('--embedding', type=Path, default=os.getenv('EMBEDDING_DIR') or root / 'models/Qwen3-Embedding-0.6B')
    default_weights = 'runs/stvm-address-001/stage3/best.safetensors' if server_layout else 'best.safetensors'
    parser.add_argument('--weights', type=Path, default=root / default_weights)
    parser.add_argument('--debug', action='store_true', help='查看后台处理结果')
    args = parser.parse_args()
    commands = None
    if args.input_file:
        try:
            commands = args.input_file.read_text(encoding='utf-8-sig').splitlines()
        except (OSError, UnicodeError) as error:
            parser.error(f'命令文件读取失败：{error}')
    for path in (args.model, args.embedding, args.weights, args.weights.with_name('run.json')):
        if not path.exists():
            parser.error(f'找不到 {path}，请核对路径。')
    if server_layout:
        sys.path.insert(0, str(root / 'project'))
    os.environ['EMBEDDING_DIR'] = str(args.embedding.resolve())

    from evaluate import load_checkpoint
    from memory import Session

    print('正在加载记忆模型（实验性自然对话模式）…', flush=True)
    model = load_checkpoint(args.model, args.weights)
    session = Session(model, 'interactive', 'stvm', conversational=True)
    from background import BackgroundMemory
    with BackgroundMemory(session, debug=args.debug) as worker:
        if commands is not None:
            interact(worker, iter(commands))
            if any(line.strip().lower() == 'exit' for line in commands):
                return
        interact(worker)


if __name__ == '__main__':
    main()
