import os
import pty
import select
import sys
import time

ROWS = 40
COLS = 120
BASE = os.getcwd()
REPORT = os.path.join(BASE, ".nvim_probe", "report.txt")
READY = os.path.join(BASE, ".nvim_probe", "ready.txt")


def run(keys, wait=30.0):
    for p in (REPORT, READY):
        if os.path.exists(p):
            os.remove(p)
    pid, fd = pty.fork()
    if pid == 0:
        os.environ["TERM"] = "xterm-256color"
        os.environ["LINES"] = str(ROWS)
        os.environ["COLUMNS"] = str(COLS)
        os.execvp("nvim", ["nvim", "-c", "luafile .nvim_probe/report.lua", ".nvim_probe/behavior.py"])
    out = bytearray()

    def drain(t=0.2):
        while select.select([fd], [], [], t)[0]:
            try:
                data = os.read(fd, 65536)
            except OSError:
                return
            if not data:
                return
            out.extend(data)

    start = time.time()
    while time.time() - start < 40 and not os.path.exists(READY):
        drain(0.3)
    time.sleep(1.5)
    drain(0.3)
    for chunk in keys:
        os.write(fd, chunk)
        time.sleep(0.8)
        drain(0.2)
    deadline = time.time() + wait
    while time.time() < deadline and not os.path.exists(REPORT):
        drain(0.3)
    time.sleep(0.5)
    try:
        os.write(fd, b"\x1b:qa!\r")
    except OSError:
        pass
    time.sleep(1.0)
    try:
        os.waitpid(pid, 0)
    except ChildProcessError:
        pass
    return out.decode("utf-8", "replace")


# Each element is written as one chunk, then a pause, so blink sees each
# keystroke the way a person types it.
CASES = {
    "bare_paren": dict(keys=[b"j", b"A", b"("]),
    "quote": dict(keys=[b"j", b"A", b"x", b" ", b"=", b" ", b'"']),
    "bracket": dict(keys=[b"j", b"A", b"a", b"["]),
    "brace": dict(keys=[b"j", b"A", b"d", b"{"]),
    "sig": dict(keys=[b"j", b"A", b"m", b"a", b"t", b"h", b".", b"p", b"o", b"w", b"("]),
    "sig_comma": dict(keys=[b"j", b"A", b"m", b"a", b"t", b"h", b".", b"p", b"o", b"w", b"(", b"1", b","]),
    "sig_second": dict(keys=[b"j", b"A", b"m", b"a", b"t", b"h", b".", b"p", b"o", b"w", b"(", b"1", b",", b" "]),
    "accept": dict(keys=[b"j", b"A", b"m", b"a", b"t", b"h", b".", b"p", b"o", b"\t"]),
    "close_paren": dict(keys=[b"j", b"A", b"(", b")"]),
    "backspace_pair": dict(keys=[b"j", b"A", b"(", b"\x7f"]),
}

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "bare_paren"
    run(**CASES[which])
    print(open(REPORT).read() if os.path.exists(REPORT) else "NO REPORT")
