"""A-MAC signals and event-time FadeMem dynamics. Timestamps in UTC seconds."""
from dataclasses import dataclass, replace
import math
import re

from data import require

HOUR = 3600


@dataclass(frozen=True)
class Policy:
    weights: tuple = (.35, .25, .15, .05, .20)
    threshold: float = .30
    cost: float = .03
    admission_hours: float = 6
    short_hours: float = 6
    stable_hours: float = 24
    importance_scale: float = .8
    promote: float = .7
    demote: float = .3
    gain: float = .25
    window: float = HOUR
    saturation: float = 3
    epsilon: float = .1
    idle: float = 72 * HOUR
    protection: float = 600
    max_protected: int = 8
    gate_threshold: float = .85
    key_min: float | None = None
    key_margin: float | None = None

    def __post_init__(self):
        require(0 <= self.gate_threshold <= 1 and (
            (self.key_min is None and self.key_margin is None) or
            (self.key_min is not None and self.key_margin is not None and
             0 < self.key_min <= 1 and 0 < self.key_margin <= 2)), '门控配置错误')
        require(len(self.weights) == 5 and min(self.weights) >= 0 and
                math.isclose(sum(self.weights), 1), '准入权重错误')
        require(0 <= self.cost < self.threshold <= 1 and 0 < self.epsilon < self.threshold
                and 0 <= self.demote < self.promote <= 1 and 0 <= self.gain <= 1,
                '策略阈值错误')
        require(all(math.isfinite(val) and val > 0 for val in (
            self.admission_hours, self.short_hours, self.stable_hours, self.window,
            self.saturation, self.idle)) and 0 <= self.importance_scale < math.inf
            and 0 <= self.protection <= 600 and 0 <= self.max_protected <= 8, '时间参数错误')


def support_score(fact, evidence):
    previous = [0] * (len(fact) + 1)
    for char in evidence:
        current = [0]
        for index, token in enumerate(fact):
            current.append(previous[index] + 1 if token == char else
                           max(previous[index + 1], current[-1]))
        previous = current
    return 2 * previous[-1] / max(1, len(fact) + len(evidence))


def prior(attribute, evidence):
    if re.search('举例|打个比方|闲聊|无关|旧资料|不涉及这次', evidence):
        return .05
    if re.search('偏好|惯例|常用|长期|默认', attribute):
        return .9
    if re.search('临时|心情|即时状态', attribute):
        return .3
    return .7


def admission(op, address, similarity, now, policy):
    require(0 <= similarity <= 1, '相似度越界')
    subject, attribute, scope = address
    fact = subject + attribute + (scope if scope != '当前' else '') + op['value']
    age = now - op.get('mentioned_at', now)
    require(0 <= age <= now, '消息时间错误')
    flags = ('explicit_reuse', 'task_dependency')
    probs = [op.get(name + '_prob', float(op.get(name, False))) for name in flags]
    require(all(0 <= prob <= 1 for prob in probs), '准入概率错误')
    signals = dict(U=max(probs), C=support_score(fact, op['evidence']),
                   N=max(0., 1. - similarity), R=2 ** (-age / HOUR / policy.admission_hours),
                   T=prior(attribute, op['evidence']))
    score = sum(weight * val for weight, val in zip(policy.weights, signals.values()))
    return score, signals


def layer(previous, importance, policy):
    if importance >= policy.promote:
        return 'LML'
    if importance < policy.demote:
        return 'SML'
    return previous


def refresh(entry, relevant, policy):
    hours = (entry.settled - entry.touched) / HOUR
    importance = (.45 * relevant + .35 * entry.frequency / (1 + entry.frequency)
                  + .20 * 2 ** (-hours / 6))
    return replace(entry, importance=importance, layer=layer(entry.layer, importance, policy))


def decay(entry, now, policy):
    """Settle one interval with fixed left-end importance and layer."""
    start = (entry.settled - entry.touched) / HOUR
    end = (now - entry.touched) / HOUR
    half, shape = (policy.stable_hours, .8) if entry.layer == 'LML' else (policy.short_hours, 1.2)
    delta = ((end / half)**shape - (start / half)**shape) * math.exp(
        -policy.importance_scale * entry.importance)
    return replace(entry, strength=entry.strength * 2 ** (-delta), settled=now,
                   frequency=entry.frequency * 2 ** (-(end-start)/3),
                   accesses=tuple(stamp for stamp in entry.accesses if stamp > now-policy.window))


def settle(entry, now, policy):
    """Hourly logical ticks independent of service polling; relevance expires after a tick."""
    if now >= entry.expires_at:
        return None, 'expired'
    protected = entry.pinned or now < entry.protected_until
    if not protected and now - entry.touched >= policy.idle:
        return None, 'idle'
    while entry.next_tick <= now:
        entry = decay(entry, entry.next_tick, policy)
        entry = refresh(replace(entry, next_tick=entry.next_tick + HOUR), False, policy)
        if entry.strength <= policy.epsilon and not protected:
            return None, 'weak'
        if entry.strength == 0 and not entry.accesses and entry.frequency == 0:
            entry = replace(entry, next_tick=now + HOUR)
            break
    if entry.settled < now:
        entry = decay(entry, now, policy)
    if not protected and entry.strength <= policy.epsilon:
        return None, 'weak'
    return entry, None


def reinforce(entry, now, policy):
    gain = policy.gain * math.exp(-len(entry.accesses) / policy.saturation)
    strength = entry.strength + gain * (1-entry.strength)
    updated = replace(entry, strength=strength, decay_start=strength,
                      frequency=entry.frequency+1, hits=entry.hits+1,
                      touched=now, accesses=entry.accesses+(now,), next_tick=now+HOUR)
    return refresh(updated, True, policy)
