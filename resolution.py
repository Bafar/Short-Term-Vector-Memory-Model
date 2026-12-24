"""Conservative conflict routing for conversational sessions."""
import re
from dataclasses import dataclass

from conversation import CHANGE, generate
from semantic import fact_text, similarities


@dataclass(frozen=True)
class Candidate:
    slots: object
    parts: tuple
    expires: float


def classify(model, address, old, action):
    prompt = ('判断同一人的新陈述相对旧记录的关系。只输出一个字母，不解释。'
              'A 同义重复；B 两条可以同时成立，如多种偏好；C 现状改变；D 纠正错误；'
              'E 明确撤销旧事实；F 无关或无效；G 不确定。不能把愿望当作事实。'
              f'旧记录：{address[:3]}={old}。新陈述：{action["evidence"]}。关系：')
    try:
        response = generate(model, prompt, 8).upper()
    except ValueError:
        return 'UNCERTAIN'
    return dict(A='REINFORCE', B='APPEND', C='CHANGE', D='CORRECT', E='RETRACT',
                F='IGNORE').get(response, 'UNCERTAIN')


def resolve(session, action):
    base = (action['subject'], action['attribute'], action['scope'])
    pool = [addr for addr in session.entries if addr[:3] == base]
    if action['intent'] == 'RETRACT':
        return 'RETRACT', action['target']
    value = action['value']
    evidence = action['evidence']
    tag = session._tag(base, value)
    if action['tentative']:
        return 'UNCERTAIN', base
    negative = re.search('不再|不喜欢|不想|不是|不喝|不吃|没有|别再|不改|不要|并非', evidence)
    if negative:
        for addr in session.entries:
            if addr[0] != base[0]:
                continue
            if session.matches(addr, value) and re.search('不(?:再)?(?:喜欢|想要|偏爱)', evidence):
                if any(word in addr[1] and word in evidence for word in ('喜欢', '想要', '偏爱')):
                    return 'RETRACT', addr
        return 'IGNORE', base
    if not pool and re.search('更正|纠正|改为|改成|换成|改用', evidence):
        related = {addr: entry for addr, entry in session.entries.items()
                   if addr[0] == base[0] and addr[2] == base[2]}
        if related:
            vector = session.encoder.encode([fact_text(base, value)])[0]
            scores = similarities(vector, related)
            pool = [addr for addr in related if scores[addr] >= session.policy.gate_threshold]
            if pool:
                if len(pool) != 1:
                    return 'UNCERTAIN', base
                addr = pool[0]
                old = session._decode(related[addr])
                if not session.matches(addr, old):
                    return 'UNCERTAIN', base
                verdict = classify(session.model, addr, old, action)
                if verdict in ('CHANGE', 'CORRECT'):
                    return verdict, addr
                if verdict == 'APPEND':
                    return 'NEW', base
                return 'UNCERTAIN', base
    for addr in pool:
        if session.matches(addr, value):
            return 'REPEAT', addr
    if not pool:
        return 'NEW', base
    candidate = session.candidates.get(tag)
    confirmed = candidate is not None and session._decode(candidate) == value
    explicit = CHANGE.search(evidence) or re.search('搬到|搬去|换到|改到|说错|更换|变成|改了|改在', evidence)
    additive = re.search('也|另外|同时|还喜欢|还想|还有|又买', evidence)
    preferences = re.search('喜欢|偏爱|爱好|兴趣', base[1])
    options = []
    for addr in pool:
        old = session._decode(session.entries[addr])
        if not session.matches(addr, old):
            return 'UNCERTAIN', base
        options.append((addr, old))
    targets = [item for item in options if item[1] in evidence]
    addr, old = targets[0] if len(targets) == 1 else options[-1]
    verdict = classify(session.model, addr, old, action)
    unique = len(pool) == 1 or len(targets) == 1
    if verdict == 'RETRACT' and unique and old in evidence and re.search('撤销|删除|忘掉|取消', evidence):
        return 'RETRACT', addr
    if explicit and unique and not additive:
        return ('CORRECT' if re.search('纠正|更正|说错', evidence) else 'CHANGE'), addr
    if verdict == 'REINFORCE' and not preferences and not additive and not any(char.isdigit() for char in old + value):
        if len(pool) != 1 or not any(char in old for char in value):
            return 'UNCERTAIN', base
        action['value'] = old
        return 'REPEAT', addr
    if not explicit and (preferences or (verdict == 'APPEND' and (additive or re.search('拥有|成员|兴趣|收藏', base[1])))):
        suffix = 1
        while base + (str(suffix),) in session.entries:
            suffix += 1
        return 'APPEND', base + (str(suffix),)
    if unique and not additive and (confirmed or (verdict in ('CHANGE', 'CORRECT') and re.search('现在|如今|目前|其实|实际', evidence))):
        return ('CORRECT' if verdict == 'CORRECT' else 'CHANGE'), addr
    return ('IGNORE' if verdict == 'IGNORE' else 'UNCERTAIN'), base
