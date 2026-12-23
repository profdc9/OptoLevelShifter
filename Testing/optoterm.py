#!/usr/bin/env python3
"""Interactive FT232H pin panel for the OptoLevelShifter board.

    ./optoterm.py          USB terminals 0-3 are outputs, 4-7 are inputs
    ./optoterm.py --sim    run without hardware (4-7 follow 0-3)

Toggle outputs, put a square wave of 1 Hz to 40 kHz on any of them, and watch
the level, frequency and duty cycle of every pin.  Needs optotest.py alongside.
"""
import argparse
import collections
import ctypes as C
import curses
import sys
import threading
import time

from optotest import Ft232h, TestError

FMIN, FMAX = 1.0, 40000.0
STEPS = [m * 10 ** e for e in range(5) for m in (1, 2, 5) if m * 10 ** e <= FMAX] + [40000]
CHUNK = 4800                         # bytes, about 10 ms
QUEUED = 3                           # chunks in flight: covers scheduling delays


def plan(freq):
    """Return (baud, half period in samples, sample rate, actual frequency).

    The sample clock is 480 MHz / e for whole e, and 20 x the baud setting.
    Pick the clock near 400-500 kHz that divides best into this frequency.
    """
    top = int(500e3 / (2 * freq))
    best = None
    for n in range(top, max(0, int(400e3 / (2 * freq)) - 1, top - 200), -1):
        e = max(960, round(480e6 / (2 * n * freq)))
        rate = 480e6 / e
        err = abs(rate / (2 * n) - freq)
        if best is None or err < best[0]:
            best = err, round(rate / 20), n, rate
    _, baud, n, rate = best
    return baud, n, rate, rate / (2 * n)


class Wave:
    """Makes the output byte stream."""

    def __init__(self):
        self.level = 0               # static levels, one bit per pin
        self.square = 0              # pins carrying the square wave
        self.half = 1
        self.pos = 0

    def chunk(self, size):
        n, sq = self.half, self.square
        lo = bytes([self.level & ~sq & 0xFF])
        hi = bytes([(self.level | sq) & 0xFF])
        if not sq:
            return lo * size
        pos = self.pos % (2 * n)
        self.pos = (pos + size) % (2 * n)
        if 2 * n <= size:
            one = lo * n + hi * n
            return (one * (size // (2 * n) + 2))[pos:pos + size]
        out = b""
        while len(out) < size:
            end = n if pos < n else 2 * n
            k = min(end - pos, size - len(out))
            out += (lo if pos < n else hi) * k
            pos = (pos + k) % (2 * n)
        return out


class Meter:
    """Level, frequency and duty of all eight pins from the sample stream."""
    TABLES = [bytes(v >> b & 1 for v in range(256)) for b in range(8)]
    WINDOW = 0.4                     # s between display updates of freq/duty
    QUIET = 2.5                      # s without an edge before "steady"

    def __init__(self, rate):
        self.rate = rate
        self.total = 0
        self.buf = []
        self.size = 0
        self.last = None             # last sample byte
        self.edge = [None] * 8       # sample index of last rising edge
        self.freq = [None] * 8
        self.duty = [None] * 8
        self.start = self.now = None

    def feed(self, data):
        if not data:
            return
        self.now = time.monotonic()
        if self.start is None:       # start the clock after the first data
            self.start, self.skip = self.now, len(data)
        self.buf.append(data)
        self.size += len(data)
        if self.size >= self.WINDOW * self.rate:
            self._window(b"".join(self.buf))
            self.buf, self.size = [], 0
        self.last = data[-1]

    def _window(self, data):
        prev = getattr(self, "tail", data[:1])
        self.tail = data[-1:]
        joined = prev + data         # so an edge on the boundary is seen
        base = self.total - 1        # index of joined[0]
        self.total += len(data)
        for b in range(8):
            bits = joined.translate(self.TABLES[b])
            edges = bits.count(b"\0\1")
            if edges:
                last = base + bits.rfind(b"\0\1") + 1
                if self.edge[b] is not None:
                    self.freq[b] = edges * self.rate / (last - self.edge[b])
                elif edges > 1:
                    first = base + bits.find(b"\0\1") + 1
                    self.freq[b] = (edges - 1) * self.rate / (last - first)
                self.edge[b] = last
                self.duty[b] = bits.count(1) / len(bits)
            elif self.edge[b] is None or \
                    self.total - self.edge[b] > self.QUIET * self.rate:
                self.edge[b] = self.freq[b] = self.duty[b] = None

    def speed(self):
        """Received samples per second / expected; below 1 means gaps."""
        if self.start is None or self.now - self.start < 1.5:
            return None
        got = self.total + self.size - self.skip
        return got / (self.now - self.start) / self.rate


class Panel:
    """Pin state plus the threads that stream it.  Subclasses supply the I/O."""

    def __init__(self):
        self.outputs = 0x0F
        self.wave = Wave()
        self.error = None
        self.threads = []
        self.want = 1000.0
        self.meter = None

    def start(self):
        self.baud, self.wave.half, self.rate, self.freq = plan(self.want)
        self.wave.pos = 0
        self.meter = Meter(self.rate)
        self.stopping = self.drained = False
        self.setup()
        self.threads = [threading.Thread(target=self._guard, args=(f,), daemon=True)
                        for f in self.loops()]
        for t in self.threads:
            t.start()

    def _guard(self, fn):
        try:
            fn()
        except Exception as e:       # shown by the UI thread
            self.error = self.error or str(e)
            self.stopping = self.drained = True

    def stop(self):
        self.stopping = True
        for t in self.threads:
            t.join(6)
        self.threads = []

    def restart(self, change):
        self.stop()
        if not self.error:
            change()
            self.start()

    def set_freq(self, f):
        self.restart(lambda: setattr(self, "want", min(FMAX, max(FMIN, f))))

    def flip_direction(self, pin):
        def change():
            self.outputs ^= 1 << pin
            self.wave.level &= ~(1 << pin)
            self.wave.square &= ~(1 << pin)
        self.restart(change)


class HwPanel(Panel):
    def __init__(self, serial):
        super().__init__()
        self.dev = Ft232h(serial)
        d = self.dev
        L = d.lib
        L.ftdi_write_data_submit.restype = C.c_void_p
        L.ftdi_write_data_submit.argtypes = [C.c_void_p, C.c_char_p, C.c_int]
        L.ftdi_transfer_data_done.argtypes = [C.c_void_p]
        L.ftdi_write_data_set_chunksize.argtypes = [C.c_void_p, C.c_uint]
        # One USB transfer per chunk, so queued chunks cannot interleave.
        d._ck(L.ftdi_write_data_set_chunksize(d.ctx, CHUNK))
        d._mode(0, 0x00)
        d._mode(0, 0x04)             # synchronous bit-bang, nothing driven yet

    def setup(self):
        d = self.dev
        d._ck(d.lib.ftdi_set_baudrate(d.ctx, self.baud))
        d._ck(d.lib.ftdi_tcioflush(d.ctx))
        d._mode(self.outputs, 0x04)

    def loops(self):
        return self._writer, self._reader

    def _writer(self):
        d, queue = self.dev, collections.deque()

        def finish():
            tc, data = queue.popleft()
            n = d.lib.ftdi_transfer_data_done(tc)
            if n != len(data):
                raise TestError("USB write failed; was the board unplugged?")
        try:
            while not self.stopping:
                data = self.wave.chunk(CHUNK)
                tc = d.lib.ftdi_write_data_submit(d.ctx, data, len(data))
                if not tc:
                    raise TestError("USB write failed; was the board unplugged?")
                queue.append((tc, data))
                if len(queue) >= QUEUED:
                    finish()
        finally:
            while queue:             # reader is still running, so these complete
                finish()
            self.drained = True

    def _reader(self):
        d, buf = self.dev, C.create_string_buffer(4096)
        while True:
            last = self.drained
            n = d._ck(d.lib.ftdi_read_data(d.ctx, buf, len(buf)))
            self.meter.feed(buf.raw[:n])
            if last and n == 0:
                return

    def close(self):
        self.stop()
        self.dev.close()


class SimPanel(Panel):
    def setup(self):
        pass

    def loops(self):
        return (self._run,)

    def _run(self):
        t, sent = time.monotonic(), 0
        while not self.stopping:
            d = self.wave.chunk(CHUNK)
            o = self.outputs
            self.meter.feed(d.translate(bytes(
                (v & o) | ((v & o & 15) << 4 & ~o) for v in range(256))))
            sent += CHUNK
            time.sleep(max(0, t + sent / self.rate - time.monotonic()))

    def close(self):
        self.stop()


def fmt_freq(f):
    if f is None:
        return "steady"
    return f"{f / 1e3:.3f} kHz" if f >= 1000 else f"{f:.2f} Hz"


def parse_freq(s):
    s = s.strip().lower().replace("hz", "").strip()
    mult = 1000 if s.endswith("k") else 1
    f = float(s.rstrip("k")) * mult
    if not FMIN <= f <= FMAX:
        raise ValueError
    return f


HELP = [
    "Up/Down   choose a pin          Space  output high / low",
    "0-7       flip that output      t      square wave on / off",
    "f         type a frequency      + / -  next / previous frequency",
    "d         output <-> input      a      all outputs low",
    "q         quit",
]


def ui(scr, p):
    curses.curs_set(0)
    curses.use_default_colors()
    for i, c in enumerate((curses.COLOR_GREEN, curses.COLOR_YELLOW, curses.COLOR_RED), 1):
        curses.init_pair(i, c, -1)
    green, yellow, red = (curses.color_pair(i) for i in (1, 2, 3))
    scr.timeout(80)
    sel, msg = 0, ""
    agreed = [time.monotonic()] * 8  # when each pin last read as it was set

    def put(y, x, s, attr=0):
        h, w = scr.getmaxyx()
        if 0 <= y < h and x < w - 1:
            scr.addnstr(y, x, s, w - 1 - x, attr)

    def ask_freq():
        s = ""
        while True:
            scr.move(16, 0)
            scr.clrtoeol()
            put(16, 2, f"Frequency, 1 to 40k Hz: {s}_", curses.A_BOLD)
            k = scr.getch()
            if k in (10, 13, curses.KEY_ENTER):
                return s
            if k == 27:
                return ""
            if k in (8, 127, curses.KEY_BACKSPACE):
                s = s[:-1]
            elif 32 < k < 127 and len(s) < 12:
                s += chr(k)

    while True:
        if p.error:
            raise TestError(p.error)
        m, w = p.meter, p.wave
        scr.erase()
        put(0, 2, "OptoLevelShifter FT232H pins"
            + ("   [SIMULATED]" if isinstance(p, SimPanel) else ""), curses.A_BOLD)
        put(1, 2, f"Square wave: {fmt_freq(p.freq)}  (shared by every pin set to SQUARE)")
        put(3, 2, f"{'USB':<5}{'Direction':<11}{'Set to':<9}{'Reads':<8}"
            f"{'Frequency':>13}{'High':>8}", curses.A_UNDERLINE)
        v = m.last
        for b in range(8):
            y, bit = 4 + b, 1 << b
            is_out = p.outputs & bit
            put(y, 0, ">" if b == sel else " ", curses.A_BOLD)
            put(y, 2, f"{b:<5}{'output' if is_out else 'input':<11}",
                curses.A_REVERSE if b == sel else 0)
            sq = w.square & bit
            put(y, 18, ("SQUARE" if sq else "HIGH" if w.level & bit else "low")
                if is_out else "-", yellow if sq else 0)
            moving = m.edge[b] is not None
            if v is None:
                put(y, 27, "...")
            elif moving and (m.freq[b] or 0) > 5:
                put(y, 27, "moving", yellow)
                agreed[b] = time.monotonic()
            else:
                hi = v & bit
                put(y, 27, "HIGH" if hi else "low", green | curses.A_BOLD if hi else 0)
                if not is_out or sq or moving or bool(hi) == bool(w.level & bit):
                    agreed[b] = time.monotonic()
                elif time.monotonic() - agreed[b] > 0.5:
                    put(y, 58, "held by something", red)
            put(y, 35, f"{fmt_freq(m.freq[b]):>13}")
            if m.duty[b] is not None and (m.freq[b] or 0) > 5:
                put(y, 48, f"{m.duty[b] * 100:>6.0f} %")
        s = m.speed()
        if s is not None and s < 0.99:
            put(13, 2, f"USB is not keeping up ({s * 100:.0f} %): the real "
                "frequency is lower than shown.", red)
        put(14, 2, msg, red)
        for i, line in enumerate(HELP):
            put(16 + i, 2, line, curses.A_DIM)
        scr.refresh()

        k = scr.getch()
        if k == -1:
            continue
        msg = ""

        def need_output(b):
            return "" if p.outputs & (1 << b) else \
                f"USB {b} is an input. Select it and press d to make it an output."

        if k in (ord("q"), ord("Q")):
            return
        if k in (curses.KEY_UP, ord("k")):
            sel = (sel - 1) % 8
        elif k in (curses.KEY_DOWN, ord("j")):
            sel = (sel + 1) % 8
        elif k == ord(" ") or ord("0") <= k <= ord("7"):
            b = sel if k == ord(" ") else k - ord("0")
            msg = need_output(b)
            if not msg:
                if w.square & (1 << b):
                    w.square &= ~(1 << b)
                    w.level &= ~(1 << b)
                else:
                    w.level ^= 1 << b
        elif k == ord("t"):
            msg = need_output(sel)
            if not msg:
                w.square ^= 1 << sel
                w.level &= ~(1 << sel)
        elif k == ord("a"):
            w.square = w.level = 0
        elif k == ord("d"):
            p.flip_direction(sel)
        elif k in (ord("+"), ord("=")):
            p.set_freq(next((f for f in STEPS if f > p.want * 1.001), FMAX))
        elif k in (ord("-"), ord("_")):
            p.set_freq(next((f for f in reversed(STEPS) if f < p.want * 0.999), FMIN))
        elif k == ord("f"):
            s = ask_freq()
            if s:
                try:
                    p.set_freq(parse_freq(s))
                except ValueError:
                    msg = "Enter a frequency from 1 to 40000, such as 2500 or 2.5k."


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", action="store_true", help="run without hardware")
    ap.add_argument("--serial", help="FT232H serial number, if several are plugged in")
    a = ap.parse_args()
    p = None
    try:
        p = SimPanel() if a.sim else HwPanel(a.serial)
        p.start()
        curses.wrapper(ui, p)
        return 0
    except (TestError, curses.error) as e:
        print(f"optoterm: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    finally:
        if p:
            p.close()


if __name__ == "__main__":
    sys.exit(main())
