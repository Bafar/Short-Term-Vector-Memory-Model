"""One ordered worker per live session; reads are barriers for earlier writes."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import time


class BackgroundMemory:
    def __init__(self, session, debug=False):
        self.session = session
        self.debug = debug
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='stvm')
        self.pending = deque()

    def _write(self, text, timestamp):
        return self.session.write(text, timestamp, self.session.revision)

    def submit(self, text):
        while self.pending and (self.pending[0].done() or len(self.pending) >= 32):
            self._collect()
        self.pending.append(self.pool.submit(self._write, text, time.time()))

    def _collect(self):
        result = self.pending.popleft().result()
        if self.debug:
            print('[后台]', result['status'], *result.get('routes', []), result.get('reason', ''))

    def flush(self):
        while self.pending:
            self._collect()

    def ask(self, question):
        self.flush()
        return self.session.ask(question, time.time())

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.pool.shutdown(wait=True)
        self.flush()
