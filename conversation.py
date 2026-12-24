"""Extract short grounded values and answer from verified vector reconstructions."""
import re

from data import require


UNCERTAIN = re.compile('假如|如果|要是|可能|还没决定|没想好|不知道|也许|是否|是不是|怎么办|什么|怎么|哪|谁|几点|多少|为何|能否|有没有|[吗呢？?]$')
CHANGE = re.compile('改为|改成|改用|换成|换为|更正|纠正|还是|决定|实际是|现在改')


def generate(model, instruction, limit=64):
    output = model.generate_text(model.prompt(instruction), limit, active=False)
    require(output is not None, '输出过长，已跳过')
    return output.strip().strip('。')


def resolve_subject(model, clause, context):
    if not re.search('他们|她们|它们|他|她|它|那里|那边', clause) or not context:
        return clause
    prompt = ('只改写代词，替换为前文明确提到的实体名。保留第一人称和其余文字。'
              '若不确定请原样输出。只输出改写后的短句。前文：' + str(context[-4:]) + '。短句：' + clause)
    resolved = generate(model, prompt)
    for row in context:
        for name in (row[0], row[3]):
            if name and name != '我' and name in resolved and name not in clause:
                return re.sub('他们|她们|它们|他|她|它|那里|那边', name, clause, count=1)
    return clause


def parse_clause(model, clause, context):
    resolved = resolve_subject(model, clause, context)
    prompt = ('找出句子中最值得记住的答案，输出格式：关系|答案。答案必须从原文复制一个最短的名词或数值，不能有动词和量词。'
              '例：我想买相机→想买的物品|相机；快递的收件人是林月→快递收件人|林月；手机放在桌上→手机位置|桌上；'
              '我骑自行车回家→交通工具|自行车。现在提取：' + resolved)
    raw = model.generate_text(model.prompt(prompt), 48, active=False) or ''
    label, _, value = raw.strip('|').rpartition('|')
    value = value.strip()
    label = label.strip()
    if not value or value not in clause or value == clause or resolved.startswith(value + '是'):
        alt = generate(model, '只摘取下面陈述中的信息值，逐字复制原文中的最短答案。只输出答案：' + resolved)
        value = alt.strip('“”')
    require(value and value in clause and value != clause, '无法从原文定位独立的值')
    if resolved.startswith(value + '是'):
        value = resolved[len(value) + 1:]
    require(value in clause and value, '信息值缺少依据')
    phrase = re.search(r'(?:喜欢|偏爱|希望|想要|想)(?:穿|吃|喝|买|用|住|养|选|带)?([^的去看，。]{2,10})$', clause)
    if phrase and value in phrase[1] and not re.search('不|也|了|还|和|吧|把|将|到|叫|改|在', phrase[1]):
        value = phrase[1]
    transfer = re.search(r'把(.{1,12}?)(叫作|命名为|改名为|挪到|移到|搬到)(.{1,12})$', resolved)
    if transfer and transfer[3] in clause:
        value, label = transfer[3], transfer[1] + transfer[2]
    placement = re.fullmatch(r'(.{1,16}?)(?:存放|收|放|藏|摆|寄存)在(.{1,12}?)(?:里面|里)?', resolved)
    if placement and placement[2] in clause:
        value, label = placement[2], '存放位置'
    prefix, _, suffix = resolved.partition(value)
    prefix = re.sub('^(?:但是|不过|最近|目前|刚才)', '', prefix)
    prefix = re.sub('^我(?:还|也|又)(?=喜欢|偏爱|想|爱好)', '我', prefix)
    owner = re.match('^(.{1,10}?)(?:的|想要|喜欢|希望|想|决定|更喜欢|要|在|放在|是|叫|有)', prefix)
    subject = '我' if prefix.startswith('我') or not owner else owner[1]
    if prefix.startswith('我的') and len(prefix) > 3 and re.search('想|喜欢|希望', prefix[2:]):
        subject = re.split('想|喜欢|希望', prefix[2:])[0] or '我'
    if placement:
        subject = placement[1]
    relation = prefix.removeprefix(subject).removeprefix('的') + suffix
    relation = re.sub('^(?:还|也|还是|更正为|改成|现在)', '', relation).strip('的是了吧')
    if not label or value in label or label in ('当前', '事实'):
        label = relation
    if not label and subject != '我':
        label = generate(model, '只输出属性名，不输出值。例如：木制→材质，三米→长度。' + value + '→', 12)
        if value in label:
            label = '描述'
    if '决定' in prefix and relation and len(relation) < 15:
        label = relation.removeprefix('是')
    require(label and len(label) <= 32 and value not in label, '无法建立独立属性')
    relation = re.sub('^(?:也|还|又)(?=喜欢|偏爱|想)', '', relation)
    if re.search('想|喜欢|希望|打算', prefix) and not re.search('决定|确定', prefix):
        scope = '意愿'
        if re.fullmatch('(?:更)?(?:喜欢|偏爱|爱好)(?:吃|喝|看|玩|听)?', relation):
            label = relation
        if relation and relation not in label and len(relation) <= 12:
            label = relation + '·' + label
    else:
        scope = '当前'
    model.ids(value, 32)
    return dict(subject=subject, attribute=label, scope=scope, value=value,
                intent='NEW', evidence=clause, _conversation_fact=True, exact=True)


def extract_turn(model, text, addresses, recent):
    actions = []
    issues = []
    context = list(recent)
    if re.search('假如|如果|要是|假设|举例|[“”「」]', text):
        return [], ['假设或引用已跳过']
    if text.startswith(('撤销', '删除', '忘掉')):
        matches = [addr for addr in addresses if text[2:].strip() in (' / '.join(addr), ''.join(addr), addr[1])]
        require(len(matches) == 1, '未定位唯一撤销对象')
        subject, label, scope = matches[0][:3]
        return [dict(subject=subject, attribute=label, scope=scope, value='', intent='RETRACT', evidence=text, target=matches[0])], []
    clauses = [part.strip() for part in re.split('[，,；;。！!]|(?<=[？?])', text) if part.strip()]
    require(len(clauses) <= 8, '请分两轮输入')
    for clause in clauses:
        if re.fullmatch(r'(?:我|你|他|她)?[啊呀哦噢嗯呃额唉哎哈嘿哼嘛啦嗨…~～ ]+', clause):
            issues.append('纯语气词跳过')
            continue
        tentative = bool(re.search('也许|可能|或许|暂定|没想好|还没决定', clause))
        grounded = re.sub('也许|可能|或许|暂定', '', clause)
        if UNCERTAIN.search(grounded):
            issues.append('问句或未定事项跳过')
            continue
        try:
            action = parse_clause(model, grounded, context)
            require(action['value'] in clause, '无原文证据')
            action.update(evidence=clause, tentative=tentative)
            addr = tuple(action[key] for key in ('subject', 'attribute', 'scope'))
            correction = re.match(r'^(.+?)(?:改成|改为|更正为|换成|换为)', clause)
            if correction and addr not in addresses:
                target = correction[1].strip()
                matches = [old for old in addresses if old[2] == addr[2] and
                           target in (old[0] + '的' + old[1], old[0] + old[1], old[1]) and
                           (old[0] == addr[0] or target.startswith(old[0]))]
                if len({old[:3] for old in matches}) == 1:
                    addr = matches[0][:3]
                    action['subject'], action['attribute'], action['scope'] = addr
            if addr in addresses and CHANGE.search(clause):
                action['intent'] = 'CHANGE'
            actions.append(action)
            context.append([*addr, action['value']])
        except ValueError as error:
            issues.append(str(error))
    require(len(actions) <= 4, '单次最多写入四条事实')
    return actions, issues


def select_records(model, question, records):
    query = question.strip(' ？?。')
    if re.fullmatch(r'(?:我|他|她)?(?:决定|选择|确定|想要)?(?:目前|当前|现在|之前|以后)?', query):
        return []
    if re.search('最终|确定|已经|决定|订了|实际', query) and not re.search('喜欢|希望|想', query):
        records = [row for row in records if row[0][2] != '意愿']
    broad = re.fullmatch(r'(.+?)(?:都)?(喜欢(?:吃|喝|看|玩|听)?|偏爱|擅长|讨厌|爱好|想吃|想买|想要)(?:什么|哪些|啥)', query)
    if broad:
        direct = [row for row in records if row[0][0] == broad[1] and
                  row[0][1].removeprefix('更').startswith(broad[2])]
        if direct:
            return list({row[1]: row for row in direct}.values())
    if not re.search('原先|以前|之前|曾经|本来|最初|希望|喜欢|想', query):
        decisions = [(addr[0], addr[1].split('决定', 1)[1]) for addr, _ in records if '决定' in addr[1]]
        records = [(addr, value) for addr, value in records if not any(
            owner == addr[0] and verb and verb in query and addr[1].startswith(('想' + verb, '打算' + verb))
            for owner, verb in decisions)]
    selected = select_record(model, question, records)
    return [selected] if selected else []


def select_record(model, question, records):
    if not records:
        return None
    evidence = chr(10).join(f'{subject}的{label}（{scope}）：{value}'
                             for (subject, label, scope, *_), value in records)
    prompt = ('依据以下记忆回答最后一个问题，核对人物、属性、时态。后面的决定优先于较早想法。'
              '只复制冒号后的一个完整答案。没有答案就输出未知。\n' + evidence + '\n问题：' + question)
    answer = generate(model, prompt).strip('“”')
    if answer in ('未知', '无', '不知道', ''):
        return None
    matches = [record for record in records if record[1] == answer]

    if not matches:
        return None
    if len(matches) > 1:
        options = str({index: addr for index, (addr, _) in enumerate(matches, 1)})
        index = generate(model, '只输出与问题主体和关系最匹配的记录序号：' + options + ' 问题：' + question, 8)
        require(index.isdecimal() and 1 <= int(index) <= len(matches), '多条记录同值，跳过')
        return matches[int(index) - 1]
    return matches[0]
