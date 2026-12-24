"""Single-session, single-writer reference implementation. No shared global memory."""
import asyncio
from copy import copy
from resolution import Candidate, resolve
import hmac
import json
from gate import prompt
from conversation import extract_turn, select_records
from dataclasses import dataclass, replace
import math
import os
from pathlib import Path
import time

import torch
from torch.nn.functional import normalize

from data import require, validate_address, validate_op, string
from model import EXACT, INTENTS, RECALL
from policy import HOUR, Policy, admission, refresh, reinforce, settle
from semantic import fact_text, shared_encoder, similarities

PROCESS_KEY = os.urandom(32)


@dataclass(frozen=True)
class Entry:
    address: tuple
    value_tag: str
    exact: bool
    key: torch.Tensor
    slots: torch.Tensor
    semantic: torch.Tensor
    revision: int
    created: float
    touched: float
    settled: float
    next_tick: float
    strength: float
    importance: float = 0.
    layer: str = 'SML'
    frequency: float = 0.
    accesses: tuple = ()
    hits: int = 0
    protected_until: float = 0
    expires_at: float = math.inf
    pinned: bool = False
    parts: tuple = ()
    admission_score: float | None = None
    initial_strength: float | None = None
    decay_start: float | None = None
    admission_kind: str = ''


class Session:
    def __init__(self, model, session_id, model_id, capacity=64, policy=None, *, encoder=None,
                 judge=None, verification_key=None, conversational=False):
        require(1 <= capacity <= 64 and string(session_id) and string(model_id), '会话配置错误')
        self.model = model.eval()
        if policy is None and os.getenv('STVM_POLICY'):
            config = json.loads(Path(os.environ['STVM_POLICY']).read_text(encoding='utf8'))
            config['weights'] = tuple(config['weights'])
            policy = Policy(**config)
        self.policy = policy or Policy()
        self.judge = judge
        self.conversational = conversational
        self.recent = []
        self.candidates = {}
        if verification_key is None:
            verification_key = (bytes.fromhex(os.environ['STVM_VERIFY_KEY'])
                                if 'STVM_VERIFY_KEY' in os.environ else PROCESS_KEY)
        require(isinstance(verification_key, bytes) and len(verification_key) == 32, '需要32字节校验密钥')
        self._secret = verification_key
        self.encoder = shared_encoder() if encoder is None else encoder
        self.identity = (session_id, model_id, capacity)
        self.capacity = capacity
        self.entries = {}
        self.revision = 0
        self.clock = 0
        self.events = {}

    def _tag(self, address, value):
        payload = json.dumps([self.identity, address, value], ensure_ascii=False).encode()
        return hmac.digest(self._secret, payload, 'sha256').hex()

    def matches(self, address, value):
        entry = self.entries.get(tuple(address))
        return entry is not None and isinstance(value, str) and hmac.compare_digest(
            entry.value_tag, self._tag(address, value))

    def _decode(self, entry, question=RECALL):
        if not entry.parts:
            return self.model.decode(entry.slots, question)
        chunks = [self.model.decode(chunk, RECALL) for chunk in entry.slots.split(entry.parts)]
        return ''.join(chunks) if all(chunks) else None

    def _compare(self, old, value):
        previous = self._decode(old)
        if not self.matches(old.address, previous):
            return None
        args = (old.address[1], previous, value)
        if self.judge is not None:
            result = self.judge(*args)
        else:
            result = self.model.generate_text(self.model.prompt(prompt(*args)), 3, active=False)
        return result if result in ('Y', 'N') else None

    def advance(self, now):
        require(math.isfinite(now) and self.clock <= now < 1e12, '时间倒退或非法')
        self.candidates = {tag: item for tag, item in self.candidates.items() if item.expires > now}
        live, removed = {}, {}
        for addr, entry in self.entries.items():
            current, reason = settle(entry, now, self.policy)
            if reason:
                removed[addr] = reason
            else:
                live[addr] = current
        self.clock, self.entries = now, live
        if removed:
            self.revision += 1
        return removed

    def _seen(self, event_id):
        require(event_id is None or string(event_id), '事件 ID 无效')
        return event_id is not None and self._tag('event', event_id) in self.events

    async def maintain(self, interval=60, *, clock=time.time):
        """Schedule on the same event loop as this session's single writer. Cancel on close."""
        require(math.isfinite(interval) and interval > 0, '清理周期错误')
        while True:
            self.advance(max(self.clock, clock()))
            await asyncio.sleep(interval)

    def _remember(self, event_id):
        if event_id is not None:
            self.events[self._tag('event', event_id)] = self.clock
            if len(self.events) > 4096:
                del self.events[next(iter(self.events))]

    def _start(self, now, expected_revision, event_id):
        repeated = self._seen(event_id)
        require(repeated or expected_revision == self.revision, '过期写入，请重新读取')
        removed = self.advance(now)
        if repeated:
            return removed, dict(status='duplicate', revision=self.revision, changed=[], evicted=[],
                                 pruned=removed, decisions=[])
        return removed, None

    @torch.inference_mode()
    def commit(self, actions, now, expected_revision, *, event_id=None, atomic=False, context=None):
        """Validated events use the same scoring and capacity rules as free text."""
        removed, duplicate = self._start(now, expected_revision, event_id)
        if duplicate:
            return duplicate
        return self._apply(actions, now, removed, event_id, atomic, context)

    def _encode(self, op, addr, exact):
        slots = self.model.encode_value(dict(value=op['value'], exact=exact, address=list(addr[:3])))
        require(torch.isfinite(slots).all(), '编码出现非有限值')
        parts = ()
        if self.conversational:
            decoded = self.model.decode(slots, RECALL)
            if decoded != op['value'] and len(slots) < 8:
                slots = self.model.encode_value(dict(value=op['value'], exact=exact, address=list(addr[:3])),
                                                minimum_slots=len(slots) + 1)
                decoded = self.model.decode(slots, RECALL)
            if decoded != op['value'] and 1 < len(op['value']) <= 8:
                chunks = [self.model.encode_value(dict(value=char, exact=True)) for char in op['value']]
                if sum(map(len, chunks)) <= 8 and all(torch.isfinite(chunk).all() for chunk in chunks):
                    parts = tuple(map(len, chunks))
                    slots = torch.cat(chunks)
                    decoded = ''.join(self.model.decode(chunk, RECALL) or '' for chunk in chunks)
            require(decoded == op['value'], '向量回读失败')
        return slots.detach().cpu(), parts

    def _apply(self, actions, now, removed, event_id, atomic, context):
        require(len(actions) <= 4, '操作过多')
        staged = self.entries.copy()
        changed, affected, decisions = set(), [], []
        pending, additions = {}, []
        texts = {index: fact_text((op['subject'], op['attribute'], op['scope']), op['value'])
                 for index, op in enumerate(actions) if op['intent'] in ('NEW','APPEND','CHANGE','CORRECT')}
        gates = []
        if context is not None and staged:
            texts['context'] = context
        encoded = dict(zip(texts, self.encoder.encode(list(texts.values())), strict=True)) if texts else {}
        if 'context' in encoded:
            staged = self._context(staged, encoded['context'])
        for index, op in enumerate(actions):
            intent = op['intent']
            if intent == 'EMPTY':
                continue
            addr = tuple(validate_op({key: op[key] for key in ('subject','attribute','scope','intent','value')}))
            if self.conversational and op.get('_instance'):
                addr += (op['_instance'],)
            if intent in ('PROPOSAL', 'UNCERTAIN', 'FUTURE'):
                continue
            require(addr not in changed, '一轮重复地址')
            changed.add(addr)
            require(string(op.get('evidence')), '缺少证据')
            old, value = staged.get(addr), op['value']
            if intent not in ('NEW', 'APPEND'):
                require(old is not None, '无精确旧地址，需澄清')
            if intent == 'RETRACT':
                del staged[addr]
                affected.append(addr)
                continue
            if intent == 'REPEAT':
                require(self.matches(addr, value), '重复陈述与旧值冲突')
                staged[addr] = reinforce(old, now, self.policy)
                affected.append(addr)
                continue
            require(intent in ('NEW','APPEND','CHANGE','CORRECT'), '未知写入')
            require(all(isinstance(op.get(name, False), bool) for name in
                        ('exact','explicit_reuse','task_dependency','needed_next')), '标志错误')
            expires = op.get('expires_at', old.expires_at if old else math.inf)
            require(expires > now, '已过业务有效期')
            scores = similarities(encoded[index], self.entries)
            similarity = max(scores.values(), default=0.)
            if old:
                new = intent in ('NEW', 'APPEND')
                same = self.matches(addr, value)
                exact = old.exact or op.get('exact') or addr[1] in EXACT
                if new and same:
                    continue
                if not same and not exact and scores[addr] >= self.policy.gate_threshold:
                    verdict = self._compare(old, value)
                    gates.append(dict(address=addr, similarity=scores[addr], verdict=verdict))
                    if new and verdict == 'Y':
                        continue
                    if new or verdict is None:
                        return dict(status='review', revision=self.revision, changed=[], evicted=[],
                                    pruned=removed, decisions=[], gates=gates)
                elif new:
                    return dict(status='review', revision=self.revision, changed=[], evicted=[],
                                pruned=removed, decisions=[], gates=gates)
            score, signals = admission(op, addr[:3], similarity, now, self.policy)
            decision = dict(address=addr, score=score, signals=signals, threshold=self.policy.threshold,
                            reason='replace' if old else 'admit', raw_score=score)
            decisions.append(decision)
            if not old and score < self.policy.threshold:
                decision['reason'] = 'low_score'
                continue
            pending[addr] = (op, score, expires, encoded[index])
            if not old:
                additions.append(decision)

        victims = sorted((entry for addr, entry in staged.items() if addr not in changed
                          and not entry.pinned and entry.protected_until <= now),
                         key=lambda entry: (entry.strength, entry.touched, entry.address))
        evicted = []
        space = self.capacity - len(staged)
        for decision in sorted(additions, key=lambda item: (-item['score'], item['address'])):
            if space > 0:
                space -= 1
                continue
            if len(evicted) >= len(victims):
                decision['reason'] = 'no_replaceable_slot'
            else:
                victim = victims[len(evicted)]
                decision['incumbent'] = victim.strength
                if decision['score'] > victim.strength + self.policy.cost:
                    evicted.append(victim.address)
                    del staged[victim.address]
                    continue
                decision['reason'] = 'switch_cost'
            del pending[decision['address']]
        denied = len(pending) != len(decisions)
        if denied and atomic:
            return dict(status='rejected', revision=self.revision, changed=[], evicted=[],
                        pruned=removed, decisions=decisions)
        verified = []
        for addr, (op, strength, expires, vector) in pending.items():
            old = staged.get(addr)
            exact = op.get('exact', False) or addr[1] in EXACT
            key = old.key if old else self.model.address_key(list(addr[:3])).detach().cpu().float()
            require(torch.isfinite(key).all(), '无效地址向量')
            try:
                slots, parts = self._encode(op, addr, exact)
            except ValueError:
                if not self.conversational:
                    raise
                return dict(status='review', reason='向量回读失败，未提交', revision=self.revision,
                            changed=[], pruned=removed, evicted=[])
            if self.conversational:
                verified.append(op['value'])
            protected = sum(entry.protected_until > now for entry in staged.values())
            protect = (op.get('needed_next') and op.get('task_dependency') and
                       protected < self.policy.max_protected)
            entry = Entry(addr, self._tag(addr, op['value']), exact, key, slots.detach().cpu(),
                          vector.to(torch.bfloat16).clone(), self.revision+1,
                          now, now, now, now+HOUR, strength, expires_at=expires,
                          protected_until=now+self.policy.protection if protect else 0,
                          pinned=old.pinned if old else False, parts=parts,
                          admission_score=strength, initial_strength=strength, decay_start=strength,
                          admission_kind='更新' if old else '准入')
            staged[addr] = refresh(entry, bool(op.get('task_dependency')), self.policy)
            affected.append(addr)
        if affected or ('context' in encoded and staged):
            self.entries = staged
            self.revision += 1
        self._remember(event_id)
        status = ('partial' if affected else 'rejected') if denied else 'ok'
        return dict(status=status, revision=self.revision, changed=affected, evicted=evicted, verified=verified,
                    pruned=removed, decisions=decisions, gates=gates)

    def _context(self, entries, vector):
        scores = similarities(vector, entries)
        return {addr: refresh(entry, scores[addr], self.policy) for addr, entry in entries.items()}

    def observe(self, text, now):
        self.advance(now)
        if self.entries:
            self.entries = self._context(self.entries, self.encoder.encode([text])[0])
            self.revision += 1

    def pin(self, address, enabled, *, now=None):
        self.advance(self.clock if now is None else now)
        addr = tuple(address)
        require(isinstance(enabled, bool) and addr in self.entries, '固定操作错误')
        self.entries[addr] = replace(self.entries[addr], pinned=enabled)
        self.revision += 1
        self.advance(self.clock)

    def finish_task(self, subject, now):
        self.advance(now)
        for addr, entry in self.entries.items():
            if addr[0] == subject:
                self.entries[addr] = refresh(replace(entry, protected_until=0), False, self.policy)
        self.revision += 1
        self.advance(now)

    @torch.inference_mode()
    def proposals(self, text):
        """Never mutate on free-form model output. Return operations for review."""
        parsed = self.model.parse("write", text)
        require(isinstance(parsed, list) and len(parsed) <= 4, "写入列表错误")
        results = []
        for item in parsed:
            require(isinstance(item, dict), "操作格式错误")
            op = item.copy()
            evidence = op.pop("evidence", None)
            require(string(evidence) and evidence in text, "证据不在输入中")
            address = validate_op(op)
            _, logits = self.model.classify(dict(address=address, evidence=evidence))
            prob = logits[:11].softmax(0)
            label = INTENTS[prob.argmax().item()]
            flags = logits[11:].sigmoid().tolist()
            op.update(evidence=evidence, explicit_reuse=flags[0] > .5, task_dependency=flags[1] > .5,
                      explicit_reuse_prob=flags[0], task_dependency_prob=flags[1])
            results.append(dict(action=op, classifier=label, confidence=prob.max().item(),
                                agrees=label == op["intent"]))
        return results

    @torch.inference_mode()
    def write(self, text, now, expected_revision, *, event_id=None, mentioned_at=None, atomic=False):
        """Conservative automatic admission. Ambiguous or conflicting writes require review."""
        removed, duplicate = self._start(now, expected_revision, event_id)
        if duplicate:
            return duplicate
        if self.conversational:
            try:
                context = []
                for addr in self.recent:
                    entry = self.entries.get(addr)
                    if entry is not None:
                        previous = self._decode(entry)
                        if self.matches(addr, previous):
                            context.append([*addr, previous])
                actions, issues = extract_turn(self.model, text, list(self.entries), context)
                if issues and (atomic or not actions):
                    return dict(status='review', reason='；'.join(issues), changed=[], revision=self.revision, pruned=removed)
            except ValueError as error:
                return dict(status='review', reason=str(error), changed=[], revision=self.revision, pruned=removed)
            for action in actions:
                action['mentioned_at'] = now if mentioned_at is None else mentioned_at
            staged = copy(self)
            staged.candidates = self.candidates.copy()
            staged.events = self.events.copy()
            changed, decisions, evicted, routes = [], [], [], []
            for action in actions:
                base = tuple(action[key] for key in ('subject', 'attribute', 'scope'))
                tag = staged._tag(base, action['value'])
                intent, addr = resolve(staged, action)
                routes.append(intent)
                if intent == 'UNCERTAIN':
                    try:
                        slots, parts = staged._encode(action, base, True)
                        staged.candidates.pop(tag, None)
                        staged.candidates[tag] = Candidate(slots, parts, now + 1800)
                        if len(staged.candidates) > 8:
                            staged.candidates.pop(next(iter(staged.candidates)))
                    except ValueError:
                        issues.append('候选编码失败，已跳过')
                    continue
                if intent == 'IGNORE':
                    continue
                if len(addr) == 4:
                    action['_instance'] = addr[3]
                action.update(intent=intent, subject=addr[0], attribute=addr[1], scope=addr[2])
                if intent == 'RETRACT':
                    action['value'] = ''
                result = staged._apply([action], now, removed, None, atomic, text)
                decisions.extend(result.get('decisions', []))
                if result['status'] != 'ok':
                    issues.append(result.get('reason', '未通过准入或容量竞争'))
                    continue
                staged.candidates.pop(tag, None)
                evicted.extend(result.get('evicted', []))
                if intent != 'REPEAT':
                    changed.extend(result['changed'])
            if atomic and (issues or 'UNCERTAIN' in routes or 'IGNORE' in routes):
                return dict(status='rejected', revision=self.revision, changed=[], pruned=removed)
            self.entries, self.revision = staged.entries, staged.revision
            self.candidates = staged.candidates
            self._remember(event_id)
            changed = list(dict.fromkeys(changed))
            if changed:
                self.recent = [addr for addr in dict.fromkeys(changed + self.recent) if addr in self.entries][:4]
            values = []
            for addr in changed:
                if addr in self.entries:
                    value = self._decode(self.entries[addr])
                    values.append(value if self.matches(addr, value) else None)
            return dict(status=('partial' if changed else 'review') if issues else 'ok',
                        revision=self.revision, changed=changed, verified=values, evicted=evicted,
                        decisions=decisions, routes=routes, reason='；'.join(issues), pruned=removed)
        proposals = self.proposals(text)
        for p in proposals:
            a = p["action"]
            if a["intent"] in ("UNCERTAIN", "FUTURE"):
                return dict(status="review", proposals=proposals, revision=self.revision, pruned=removed)
            if a["intent"] == "PROPOSAL":
                continue
            if (not p["agrees"] or p["confidence"] < .90 or
                    a["subject"] not in a["evidence"] or
                    (a["attribute"] not in a["evidence"] and
                     (not a["attribute"].replace('的', '') or
                      a["attribute"].replace('的', '') not in a["evidence"].replace('的', ''))) or
                    (a["scope"] != "当前" and a["scope"] not in a["evidence"]) or
                    a["value"] not in a["evidence"] or
                    (a["intent"] in ("CHANGE", "CORRECT", "RETRACT") and
                     any(x in text for x in ("先别", "不要", "不确定", "考虑", "假如", "如果", "？", "?"))) or
                    (a["intent"] == "RETRACT" and not a["evidence"].startswith(("撤销", "删除", "忘掉")))):
                return dict(status="review", proposals=proposals, revision=self.revision, pruned=removed)
        actions = [proposal['action'] for proposal in proposals]
        for action in actions:
            action['mentioned_at'] = now if mentioned_at is None else mentioned_at
        return self._apply(actions, now, removed, event_id, atomic, text)

    @torch.inference_mode()
    def lookup(self, address, now=None):
        self.advance(time.time() if now is None else now)
        indexed = self.conversational and len(address) == 4
        validate_address(address[:3] if indexed else address)
        a = tuple(address)
        if indexed:
            return self.entries.get(a), []
        if a in self.entries:
            return self.entries[a], []
        # Dense similarity is for suggestions only until a threshold has been calibrated.
        pool = [k for k in self.entries if k[0] == a[0] and k[2] == a[2]]
        if not pool:
            return None, []
        q = self.model.address_key(address).float().cpu()
        scores = normalize(torch.stack([self.entries[k].key for k in pool]), dim=-1) @ normalize(q, dim=0)
        ranked = sorted(zip(scores.tolist(), pool), reverse=True)[:3]
        if (self.policy.key_min is not None and len(ranked) >= 2 and
                ranked[0][0] >= self.policy.key_min and ranked[0][0]-ranked[1][0] >= self.policy.key_margin):
            return self.entries[ranked[0][1]], ranked
        return None, ranked

    @torch.inference_mode()
    def read(self, address, now, question=RECALL, *, event_id=None, confirm=True, contextual=True):
        if contextual and question != RECALL and not self._seen(event_id):
            self.observe(question, now)
        entry, suggestions = self.lookup(address, now)
        repeated = self._seen(event_id)
        if entry is None:
            return dict(status='review' if suggestions else 'unknown', candidates=suggestions)
        raw = self._decode(entry, question)
        if not self.matches(entry.address, raw):
            return dict(status='review', answer=None, reason='decode_mismatch', reinforced=False)
        if confirm and not repeated and not suggestions:
            self.entries[entry.address] = reinforce(entry, now, self.policy)
            self.revision += 1
            self._remember(event_id)
        return dict(status='hit', answer=raw, decoded=raw, address=entry.address,
                    reinforced=confirm and not repeated and not suggestions)

    def ask(self, question, now, *, event_id=None):
        self.advance(now)
        canonical = None
        if self.conversational:
            try:
                recent = sorted(self.entries.values(), key=lambda entry: entry.revision, reverse=True)
                if len(recent) > 12:
                    scores = similarities(self.encoder.encode([question])[0], self.entries)
                    recent = sorted(sorted(recent, key=lambda entry: scores[entry.address], reverse=True)[:12],
                                    key=lambda entry: entry.revision, reverse=True)
                records = []
                for candidate in recent:
                    value = self._decode(candidate)
                    if self.matches(candidate.address, value):
                        records.append((candidate.address, value))
                selected = select_records(self.model, question, records)
                canonical = [list(item[0]) for item in selected]
            except ValueError as error:
                return [dict(status='review', reason=str(error))]
            if not canonical:
                return [dict(status='unknown', candidates=[])]
        addresses = canonical if canonical else self.model.parse('read', question)
        require(isinstance(addresses, list) and 1 <= len(addresses) <= (12 if canonical else 4), '查询列表错误')
        for addr in addresses:
            validate_address(addr[:3] if canonical else addr)
        require(len(set(map(tuple, addresses))) == len(addresses), '重复查询地址')
        repeated = self._seen(event_id)
        if not repeated:
            self.observe(question, now)
        results = [self.read(addr, now, question if len(addresses) == 1 and not canonical else RECALL,
                             confirm=not repeated, contextual=False) for addr in addresses]
        self._remember(event_id)
        return results

    def save(self, path):
        path = Path(path)
        tmp = path.with_suffix(path.suffix + '.tmp')
        torch.save(dict(format=5, key_id=self._tag('key', ''), encoder=self.encoder.identity, identity=self.identity,
                        revision=self.revision, clock=self.clock,
                        policy=vars(self.policy), events=self.events,
                        rows=[vars(entry) for entry in self.entries.values()]), tmp)
        os.replace(tmp, path)

    def restore(self, path, now=None, *, min_revision=0):
        state = torch.load(path, map_location='cpu', weights_only=True)
        require(isinstance(state, dict) and state.get('format') == 5, '只支持无明文 v5 快照')
        require(state.get('key_id') == self._tag('key', ''), '快照校验密钥或会话不匹配')
        require(state['encoder'] == self.encoder.identity, '快照语义模型不匹配')
        require(state['identity'] == self.identity and state['policy'] == vars(self.policy),
                '会话、策略、模型或容量不匹配')
        require(state['revision'] >= max(self.revision, min_revision) and state['clock'] >= self.clock,
                '拒绝回滚快照')
        rows = state['rows']
        require(all(isinstance(row.get('value_tag'), str) and len(row['value_tag']) == 64
                    and 'value' not in row and 'evidence' not in row for row in rows), '快照标签异常')
        require(all(row['semantic'].shape == (1024,) and torch.isfinite(row['semantic']).all()
                    for row in rows), '语义缓存异常')
        entries = {row['address']: Entry(**row) for row in rows}
        require(len(entries) == len(rows) <= self.capacity, '快照异常')
        timestamp = time.time() if now is None else now
        require(0 <= state['clock'] <= timestamp < 1e12 and all(
            entry.settled == state['clock'] and entry.next_tick > entry.settled
            and 0 <= entry.touched <= entry.settled and 0 <= entry.strength <= 1
            for entry in entries.values()), '快照时间或强度异常')
        self.entries, self.revision = entries, state['revision']
        self.recent, self.candidates = [], {}
        self.clock, self.events = state['clock'], state['events']
        return self.advance(timestamp)
