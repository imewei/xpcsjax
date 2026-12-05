"""A32: concurrent emitters must enqueue sequence numbers in order."""

from queue import Queue
from threading import Event, Thread

import xpcsjax.gui.ipc.emitter as emitter_module
from xpcsjax.service.events import LogLine


def test_interleaved_emits_keep_queue_order(monkeypatch):
    events: Queue = Queue()
    emitter = emitter_module.EventEmitter(events, "run")
    first_stamping, release_first, second_done = Event(), Event(), Event()
    real_replace = emitter_module.replace

    def replace(event, **kwargs):
        if event.msg == "first":
            first_stamping.set()
            assert release_first.wait(2)
        return real_replace(event, **kwargs)

    monkeypatch.setattr(emitter_module, "replace", replace)

    def send(name):
        emitter.emit(LogLine(run_id="", seq=0, level="ERROR", msg=name))
        if name == "second":
            second_done.set()

    first = Thread(target=send, args=("first",))
    second = Thread(target=send, args=("second",))
    first.start()
    assert first_stamping.wait(2)
    second.start()
    second_done.wait(0.25)
    release_first.set()
    first.join(2)
    second.join(2)
    order = [(e.seq, e.msg) for e in (events.get(timeout=2), events.get(timeout=2))]
    assert order == [(1, "first"), (2, "second")]
