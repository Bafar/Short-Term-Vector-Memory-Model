import argparse
import json
import os
from pathlib import Path

from evaluate import load_checkpoint
from memory import Session


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--embedding', type=Path, required=True)
    parser.add_argument('--weights', type=Path, default=Path('best.safetensors'))
    parser.add_argument('cases', type=Path, nargs='+')
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    os.environ['EMBEDDING_DIR'] = str(args.embedding.resolve())
    model = load_checkpoint(args.model, args.weights)
    rows = []
    for file in args.cases:
        for number, case in enumerate(json.loads(file.read_text(encoding='utf8')), 1):
            session = Session(model, str(number), 'check-chat', conversational=True)
            for turn, item in enumerate(case['turns'] + case['queries']):
                now = 60 * turn
                row = dict(suite=file.stem, case=number, turn=turn + 1)
                if isinstance(item, dict) and 'after' in item:
                    session.advance(session.clock + item['after'])
                    row.update(after=item['after'], candidates=len(session.candidates),
                               passed=len(session.candidates) == item['candidates'])
                elif isinstance(item, list):
                    question, expected = item
                    results = session.ask(question, now)
                    answers = [result['answer'] for result in results if result['status'] == 'hit']
                    wanted = expected if isinstance(expected, list) else [expected]
                    passed = (results[0]['status'] == 'unknown' if expected is None else
                              sorted(answers) == sorted(wanted) and len(results) == len(wanted))
                    row.update(question=question, expected=expected, actual=results, passed=passed)
                else:
                    spec = item if isinstance(item, dict) else {'write': item}
                    result = session.write(spec['write'], now, session.revision)
                    row.update(routes=result.get('routes', []), candidates=len(session.candidates), text=spec['write'], status=result['status'], changed=result.get('changed', []),
                               values=result.get('verified', []), reason=result.get('reason', ''))
                    if 'changes' in spec:
                        row.update(expected_changes=spec['changes'], passed=len(row['changed']) == spec['changes']
                                   and result['status'] == spec.get('status', 'ok'))
                    if 'size' in spec:
                        row.update(size=len(session.entries), expected_size=spec['size'],
                                   passed=row.get('passed', True) and len(session.entries) == spec['size'])
                    if 'candidates' in spec:
                        row.update(expected_candidates=spec['candidates'],
                                   passed=row.get('passed', True) and len(session.candidates) == spec['candidates'])
                rows.append(row)
                print(json.dumps(row, ensure_ascii=False), flush=True)
    checks = [row for row in rows if 'passed' in row]
    score = sum(row['passed'] for row in checks)
    print(f'通过 {score}/{len(checks)} 项检查', flush=True)
    if args.report:
        args.report.write_text(json.dumps(dict(passed=score, total=len(checks), rows=rows),
                                          ensure_ascii=False, indent=2), encoding='utf8')
    if not checks or score != len(checks):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
