#!/usr/bin/env python3
"""Bench tester for the OptoLevelShifter board (version 1).

The board's own FT232H drives four channels on USB terminals 0-3 and reads
four back on terminals 4-7.  The signal goes side 1 -> side 2 -> side 1, so
all eight optocoupler channels are exercised and the two sides stay isolated.

    ./optotest.py                guided test of all 8 channels, + and - outputs
    ./optotest.py wiring         print the hookup
    ./optotest.py monitor        live view (use while trimming RV1 / RV2)
    ./optotest.py timing         delay and maximum frequency of each loop
    ./optotest.py trace 2        hold loop 2 low/high and list voltages to probe
    ./optotest.py --sim [...]    run without hardware

Needs only Python 3 and libftdi1 (Ubuntu package libftdi1-2).
"""
import argparse
import ctypes as C
import ctypes.util
import random
import sys
import time

OUT_MASK = 0x0F                      # D0-D3 drive, D4-D7 read
SETTLE = 0.005                       # s, far longer than any healthy channel

# Reference designators, taken from the PCB netlist.
# input parts, comparator pins (+, -, out), LED drive, opto,
# opto receiver, + output stage, - output stage
STAGES = {
    (1, 1): ("R27 D37 D38", "U1", (5, 4, 2), "Q33 D29 D30 R23 R49", "U2",
             "Q45 R88 R92", "R96 Q52 Q53 R100", "R104 Q57 R108 R112 Q64 Q65 R116"),
    (1, 2): ("R28 D39 D40", "U1", (7, 6, 1), "Q34 D31 D32 R24 R50", "U4",
             "Q44 R87 R91", "R95 Q50 Q51 R99", "R103 Q56 R107 R111 Q62 Q63 R115"),
    (1, 3): ("R29 D41 D42", "U1", (11, 10, 13), "Q36 D33 D34 R25 R51", "U5",
             "Q43 R86 R90", "R94 Q48 Q49 R98", "R102 Q55 R106 R110 Q60 Q61 R114"),
    (1, 4): ("R30 D43 D44", "U1", (9, 8, 14), "Q37 D35 D36 R26 R52", "U7",
             "Q42 R85 R89", "R93 Q46 Q47 R97", "R101 Q54 R105 R109 Q58 Q59 R113"),
    (2, 1): ("R75 D49 D50", "U3", (7, 6, 1), "Q38 D53 D54 R77 R81", "U6",
             "Q12 R18 R19", "R20 Q14 Q13 R13", "R21 Q15 R22 R16 Q10 Q11 R15"),
    (2, 2): ("R76 D51 D52", "U3", (5, 4, 2), "Q39 D55 D56 R78 R82", "U8",
             "Q16 R31 R32", "R33 Q17 Q18 R14", "R34 Q19 R35 R17 Q20 Q21 R36"),
    (2, 3): ("R73 D45 D46", "U3", (11, 10, 13), "Q40 D57 D58 R79 R83", "U9",
             "Q22 R37 R45", "R46 Q23 Q24 R47", "R53 Q25 R54 R55 Q26 Q27 R56"),
    (2, 4): ("R74 D47 D48", "U3", (9, 8, 14), "Q41 D59 D60 R80 R84", "U10",
             "Q28 R57 R58", "R59 Q29 Q30 R60", "R61 Q31 R62 R63 Q32 Q35 R64"),
}

# (side 2 output used, side 1 output used).  Each step flips the overall
# polarity, so a pass cannot succeed if the wires were not moved.
PASSES = [("+", "+"), ("-", "+"), ("-", "-")]


class TestError(Exception):
    pass


# ---------------------------------------------------------------- hardware

class _Ctx(C.Structure):
    """struct ftdi_context, libftdi1 1.x."""
    _fields_ = [
        ("usb_ctx", C.c_void_p), ("usb_dev", C.c_void_p),
        ("read_timeout", C.c_int), ("write_timeout", C.c_int),
        ("type", C.c_int), ("baudrate", C.c_int),
        ("bitbang_enabled", C.c_ubyte), ("readbuffer", C.c_void_p),
        ("rb_offset", C.c_uint), ("rb_remaining", C.c_uint),
        ("rb_chunk", C.c_uint), ("wb_chunk", C.c_uint),
        ("max_packet", C.c_uint), ("interface", C.c_int),
        ("index", C.c_int), ("in_ep", C.c_int), ("out_ep", C.c_int),
        ("bitbang_mode", C.c_ubyte), ("eeprom", C.c_void_p),
        ("error_str", C.c_char_p), ("detach_mode", C.c_int)]


class Ft232h:
    BURST = 900                      # bytes; must fit the chip's 1 KB FIFOs
    SCALE = 20                       # bytes/s per baud, measured on an FT232H

    def __init__(self, serial=None):
        name = ctypes.util.find_library("ftdi1") or "libftdi1.so.2"
        try:
            lib = self.lib = C.CDLL(name)
        except OSError:
            raise TestError("libftdi1 not found: sudo apt install libftdi1-2")
        lib.ftdi_new.restype = C.POINTER(_Ctx)
        lib.ftdi_get_error_string.restype = C.c_char_p
        P = C.c_void_p
        lib.ftdi_get_error_string.argtypes = [P]
        lib.ftdi_usb_open_desc.argtypes = [P, C.c_int, C.c_int, C.c_char_p, C.c_char_p]
        lib.ftdi_set_bitmode.argtypes = [P, C.c_ubyte, C.c_ubyte]
        lib.ftdi_set_baudrate.argtypes = [P, C.c_int]
        lib.ftdi_set_latency_timer.argtypes = [P, C.c_ubyte]
        lib.ftdi_write_data.argtypes = [P, C.c_char_p, C.c_int]
        lib.ftdi_read_data.argtypes = [P, C.c_char_p, C.c_int]
        lib.ftdi_read_pins.argtypes = [P, C.POINTER(C.c_ubyte)]
        for f in ("ftdi_tcioflush", "ftdi_usb_close", "ftdi_free"):
            getattr(lib, f).argtypes = [P]
        self.ctx = lib.ftdi_new()
        self.is_open = False
        # Give /dev/ttyUSBn back to the kernel driver when we close.
        self.ctx.contents.detach_mode = 2
        rc = lib.ftdi_usb_open_desc(self.ctx, 0x0403, 0x6014, None,
                                    serial.encode() if serial else None)
        if rc < 0:
            why = self._err()
            hint = {-3: "Is the board's USB cable plugged in?",
                    -4: "No permission: is your user in the plugdev group?",
                    }.get(rc, "Is another program using it?")
            lib.ftdi_free(self.ctx)
            raise TestError(f"cannot open the FT232H: {why}. {hint}")
        self.is_open = True
        self._ck(lib.ftdi_set_latency_timer(self.ctx, 1))
        self.mask = 0
        self.idle()

    def _err(self):
        return (self.lib.ftdi_get_error_string(self.ctx) or b"").decode()

    def _ck(self, rc):
        if rc < 0:
            raise TestError(f"FT232H USB error: {self._err()}")
        return rc

    def _mode(self, mask, mode):
        self._ck(self.lib.ftdi_set_bitmode(self.ctx, mask, mode))

    def idle(self):
        """All pins inputs."""
        self.mask = 0
        self._mode(0, 0x01)

    def _enter(self, mode):
        self._mode(0, 0x00)
        self._mode(self.mask, mode)

    def drive(self, value):
        if self.mask != OUT_MASK:
            self.mask = OUT_MASK
            self._mode(self.mask, 0x01)
        b = bytes([value & OUT_MASK])
        self._ck(self.lib.ftdi_write_data(self.ctx, b, 1))

    def read(self):
        v = C.c_ubyte()
        self._ck(self.lib.ftdi_read_pins(self.ctx, C.byref(v)))
        return v.value

    def _burst(self, data):
        lib, n = self.lib, len(data)
        self._ck(lib.ftdi_tcioflush(self.ctx))
        if self._ck(lib.ftdi_write_data(self.ctx, bytes(data), n)) != n:
            raise TestError("short USB write")
        got, buf, end = b"", C.create_string_buffer(n), time.monotonic() + 3
        while len(got) < n:
            k = self._ck(lib.ftdi_read_data(self.ctx, buf, n - len(got)))
            got += buf.raw[:k]
            if time.monotonic() > end:
                raise TestError(f"sampling stalled after {len(got)} of {n} bytes")
        return got

    def capture(self, data, rate):
        """Clock out data at about `rate` bytes/s, sampling all pins each byte.

        Returns (samples, actual_rate); samples[i] is taken just before
        data[i] reaches the pins.
        """
        self.mask = OUT_MASK
        self._enter(0x04)
        try:
            baud = round(rate / self.SCALE)
            self._ck(self.lib.ftdi_set_baudrate(self.ctx, baud))
            return self._burst(data), baud * self.SCALE
        finally:
            self._enter(0x01)

    def close(self):
        if self.is_open:
            self.is_open = False
            self.lib.ftdi_set_bitmode(self.ctx, 0, 0x01)
            self.lib.ftdi_set_bitmode(self.ctx, 0, 0x00)
            self.lib.ftdi_usb_close(self.ctx)
            self.lib.ftdi_free(self.ctx)


class SimBoard:
    """Stand-in for a wired board.  fault: 'stuck1:N', 'stuck0:N', 'swap:A,B',
    'nomove' (operator never moves the wires), 'dead'."""
    BURST = 900
    T_FALL, T_RISE = 18e-6, 45e-6    # invented, only to exercise the code

    def __init__(self, fault=""):
        self.kind, _, arg = fault.partition(":")
        if self.kind not in ("", "stuck1", "stuck0", "swap", "nomove", "dead"):
            raise TestError(f"unknown fault {fault!r}")
        self.arg = [int(x) - 1 for x in arg.split(",")] if arg else []
        self.invert = False
        self.value = 0

    def rewire(self, pas):
        if self.kind != "nomove":
            self.invert = pas[0] != pas[1]

    def _loop(self, v):
        bits = [(v >> i & 1) ^ self.invert for i in range(4)]
        if self.kind == "dead":
            bits = [1] * 4
        elif self.kind == "swap":
            a, b = self.arg
            bits[a], bits[b] = bits[b], bits[a]
        elif self.kind in ("stuck0", "stuck1"):
            bits[self.arg[0]] = int(self.kind[-1])
        return sum(b << i for i, b in enumerate(bits))

    def drive(self, value):
        self.value = value & OUT_MASK

    def read(self):
        return self._loop(self.value) << 4 | self.value

    def capture(self, data, rate):
        out, cur = bytearray(), self._loop(data[0])
        pend = [0] * 4
        prev = data[0]
        for d in data:
            out.append(cur << 4 | (prev & OUT_MASK))
            want = self._loop(d)
            for i in range(4):
                if (want ^ cur) >> i & 1:
                    pend[i] += 1
                    need = self.T_RISE if want >> i & 1 else self.T_FALL
                    if pend[i] >= need * rate:
                        cur ^= 1 << i
                        pend[i] = 0
                else:
                    pend[i] = 0
            prev = d
        return bytes(out), rate

    def idle(self):
        pass

    close = idle


# ------------------------------------------------------------ measurements

def settle_read(dev, value):
    dev.drive(value)
    time.sleep(SETTLE)
    return dev.read() >> 4


def logic_test(dev, rounds=8):
    """Return (samples, readback_ok): samples are (driven, returned) nibbles."""
    order = list(range(16)) + [0, 15] * 4
    rng = random.Random(1)
    samples = []
    ok = True
    for _ in range(rounds):
        for v in order:
            r = settle_read(dev, v)
            ok &= (dev.read() & OUT_MASK) == v
            samples.append((v, r))
        rng.shuffle(order)
    return samples, ok


def diagnose(samples, inverted):
    """Per loop: ('ok'|'stuck0'|'stuck1'|'polarity'|'crossed'|'errors', detail)."""
    n = len(samples)
    res = []
    for ch in range(4):
        got = [r >> ch & 1 for _, r in samples]
        def errors(src, inv):
            return sum((v >> src & 1) ^ inv ^ g for (v, _), g in zip(samples, got))
        bad = errors(ch, inverted)
        if bad == 0:
            res.append(("ok", None))
        elif len(set(got)) == 1:
            res.append((f"stuck{got[0]}", None))
        elif errors(ch, not inverted) == 0:
            res.append(("polarity", None))
        else:
            src = [s for s in range(4) if s != ch
                   and min(errors(s, False), errors(s, True)) == 0]
            res.append(("crossed", src[0]) if src else ("errors", (bad, n)))
    return res


def measure_delay(dev, ch):
    """Loop delays in s: ({input edge: (delay, output level)}, sample period).

    Tries a fast sample clock first, then slower for sluggish channels.
    """
    bit, ret = 1 << ch, 4 + ch
    pre = 40
    half = (dev.BURST - pre) // 2
    data = [0] * pre + [bit] * half + [0] * (dev.BURST - pre - half)
    period = None
    for rate in (500e3, 50e3):
        s, actual = dev.capture(data, rate)
        period = 1 / actual
        found = {}
        for edge, at in (("rise", pre), ("fall", pre + half)):
            before = s[at] >> ret & 1
            seg = s[at + 1: at + half]
            after = seg[-1] >> ret & 1
            if after == before:
                break
            # last sample still at the old level, so ringing counts as delay
            k = max((i for i, x in enumerate(seg) if x >> ret & 1 == before),
                    default=-1) + 1
            found[edge] = (k * period, after)
        if len(found) == 2:
            return found, period
    return None, period


def max_frequency(dev, ch):
    """Highest square wave tried that gets through with every cycle intact."""
    best = None
    for f in (500, 1000, 2000, 3000, 5000, 7000, 10000, 15000, 20000, 30000, 50000):
        rate = min(500e3, f * 100)
        half = max(1, round(rate / f / 2))
        data = [(1 << ch) if i // half & 1 else 0 for i in range(dev.BURST)]
        s, actual = dev.capture(data, rate)
        tail = s[2 * half:]
        def edges(b):
            lv = [x >> b & 1 for x in tail]
            return sum(a != c for a, c in zip(lv, lv[1:]))
        if edges(ch) < 2 or abs(edges(ch) - edges(4 + ch)) > 1:
            break
        best = actual / half / 2
    return best


# ------------------------------------------------------------ presentation

def show_wiring(pas=PASSES[0], v2=None):
    s2, s1 = pas
    print(f"""
Hookup (8 wires; labels are the silkscreen ones)

  side 1 (USB side)                      side 2 (isolated side)
  USB 0  ->  INP 1                       OUT 1{s2} ->  INP 1
  USB 1  ->  INP 2                       OUT 2{s2} ->  INP 2
  USB 2  ->  INP 3                       OUT 3{s2} ->  INP 3
  USB 3  ->  INP 4                       OUT 4{s2} ->  INP 4
  OUT 1{s1} ->  USB 4
  OUT 2{s1} ->  USB 5                       Bench supply, 5 to 32 V, on side 2
  OUT 3{s1} ->  USB 6                       V+ and V-.
  OUT 4{s1} ->  USB 7

  * Connect NOTHING to side 1 V+. It is the USB 5 V rail; an outside supply
    there would feed straight into the FT232H and the computer.
  * Never wire a side 2 terminal to a USB terminal when side 2 is above 5 V.

Thresholds (measure from the middle pin to the V- pin)
  RV1, header J1:  1.65 V   (USB terminals swing 0 to 3.3 V)
  RV2, header J8:  {f'{v2 / 2:.1f} V' if v2 else 'half of the side 2 supply'}
""")


def parts(side, ch, sign=None):
    inp, u, (p, m, o), led, opto, rx, pos, neg = STAGES[side, ch]
    s = f"{inp}, {u} pins {p}/{m}/{o}, {led}, {opto}, {rx}"
    if sign == "+":
        s += f", {pos}"
    elif sign == "-":
        # the - stage takes its signal from the same collector as the + stage
        s += f", {neg}"
    return s


def explain(ch, kind, detail, pas):
    n = ch + 1
    s2, s1 = pas
    if kind.startswith("stuck"):
        print(f"    USB {ch + 4} never changes (always {kind[-1]}). "
              f"Find the stage with: ./optotest.py trace {n}")
        print(f"    side 1->2: {parts(1, n, s2)}")
        print(f"    side 2->1: {parts(2, n, s1)}")
    elif kind == "polarity":
        print("    Works, but with the opposite polarity: a wire is on + where "
              "it should be on -, or the reverse.")
    elif kind == "crossed":
        print(f"    USB {ch + 4} follows USB {detail} instead of USB {ch}: "
              "swapped wires, or a solder bridge between channels.")
    else:
        print(f"    {detail[0]} of {detail[1]} readings wrong: loose wire, "
              "threshold near a signal level, or a channel slower than "
              f"{SETTLE * 1e3:.0f} ms.")


def run_pass(dev, pas, rounds):
    inverted = pas[0] != pas[1]
    samples, readback = logic_test(dev, rounds)
    if not readback:
        print("  The USB 0-3 pins do not reach the level they are driven to. "
              "Look for a short\n  on those terminals (R65-R68).")
    res = diagnose(samples, inverted)
    for ch, (kind, detail) in enumerate(res):
        print(f"  loop {ch + 1}: {'PASS' if kind == 'ok' else 'FAIL'}")
        if kind != "ok" and not all(k.startswith("stuck") for k, _ in res):
            explain(ch, kind, detail, pas)
    if all(k.startswith("stuck") for k, _ in res):
        print("  All four loops are stuck, so suspect something they share: "
              "side 2 supply off or\n  reversed, RV1 or RV2 not set, U1 or U3, "
              "or the loop wires missing.")
    return readback and all(k == "ok" for k, _ in res)


def ask(prompt, sim=False):
    if sim:
        print(prompt + "[simulated]")
        return ""
    try:
        return input(prompt).strip().lower()
    except EOFError:
        raise TestError("this command needs a terminal to answer prompts")


def show_timing(dev):
    print("\nTiming, both directions in series (side 1 -> 2 -> 1):")
    print(f"  {'loop':<6}{'output goes high':>18}{'output goes low':>18}{'max frequency':>16}")
    ok = True
    period = None
    for ch in range(4):
        found, period = measure_delay(dev, ch)
        if not found:
            print(f"  {ch + 1:<6}{'does not follow a pulse':>36}")
            ok = False
            continue
        d = {level: t for t, level in found.values()}
        cols = [f"{d[lv] * 1e6:.0f} us" if lv in d else "?" for lv in (1, 0)]
        f = max_frequency(dev, ch)
        ftxt = f"{f / 1e3:.1f} kHz" if f else "< 0.5 kHz"
        print(f"  {ch + 1:<6}{cols[0]:>18}{cols[1]:>18}{ftxt:>16}")
    print(f"  Resolution {period * 1e6:.1f} us. Compare loops with each other: "
          "one that is much slower\n  than the rest usually has a weak "
          "optocoupler or a wrong resistor.")
    return ok


def cmd_test(dev, a):
    show_wiring(PASSES[0], a.v2)
    results = []
    for i, pas in enumerate(PASSES):
        if i == 0:
            msg = "Wire as above, switch side 2 on, then press Enter (q quits): "
        elif i == 1:
            msg = ("\nMove the four side 2 OUT wires from + to - (1+ to 1-, and "
                   "so on), then press Enter: ")
        else:
            msg = ("\nMove the four side 1 OUT wires from + to - as well, "
                   "then press Enter: ")
        while True:
            if ask(msg, a.sim) == "q":
                print("Stopped before the test was finished.")
                return False
            if a.sim:
                dev.rewire(pas)
            print(f"Pass {i + 1} of 3: side 2 '{pas[0]}' outputs, "
                  f"side 1 '{pas[1]}' outputs")
            good = run_pass(dev, pas, a.rounds)
            if good or a.sim:
                break
            if ask("  r = retry, Enter = carry on: ") != "r":
                break
            msg = "  Press Enter when ready: "
        results.append(good)
        if i == 0 and good:
            results.append(show_timing(dev))
    good = all(results)
    print("\n" + ("BOARD PASSED: all 8 channels, + and - outputs." if good
                  else "BOARD FAILED: see the messages above."))
    return good


def cmd_monitor(dev, a):
    print("Toggling USB 0-3 and watching USB 4-7. Ctrl+C stops.\n"
          "To centre a threshold, turn the pot until loops drop out at each "
          "end, then set it midway.\n")
    end = time.monotonic() + a.seconds if a.seconds else None
    while end is None or time.monotonic() < end:
        seen = [set() for _ in range(4)]
        for v in (0, 15, 5, 10, 0, 15, 3, 12):
            r = settle_read(dev, v)
            for ch in range(4):
                seen[ch].add((v >> ch & 1, r >> ch & 1))
        txt = []
        for ch, s in enumerate(seen):
            if s == {(0, 0), (1, 1)}:
                t = "follows"
            elif s == {(0, 1), (1, 0)}:
                t = "inverted"
            elif len({o for _, o in s}) == 1:
                t = f"STUCK {s.pop()[1]}"
            else:
                t = "ERRATIC"
            txt.append(f"{ch + 1}: {t:<9}")
        print("\r  " + "  ".join(txt), end="", flush=True)
        time.sleep(0.05)
    print()
    return True


def cmd_trace(dev, a):
    n = a.loop
    sup2 = f"{a.v2:g} V" if a.v2 else "V2"
    print(f"Loop {n}, wired with + outputs on both sides. Measure each side "
          "against its OWN V-.\nV2 is the side 2 supply. The first point that "
          "is wrong is where the fault is.")
    for level in (0, 1, 0):
        dev.drive(level << (n - 1))
        time.sleep(SETTLE)
        back = dev.read() >> (3 + n) & 1
        print(f"\nUSB {n - 1} held {'HIGH' if level else 'LOW'} "
              f"(USB {n + 3} reads {back}, should be {level})")
        for side, sup, vin in ((1, "5 V", "3.3 V"), (2, sup2, f"about {sup2} - 0.8 V")):
            _, u, (p, m, o), led, opto, rx, pos, neg = STAGES[side, n]
            other = 3 - side
            osup = sup2 if other == 2 else "5 V"
            q = rx.split()[0]
            hi = f"about {osup} - 0.8 V"
            print(f"  side {side}, INP {n}")
            print(f"    {u} pin {p:<2} input       {vin if level else 'near 0 V'}")
            print(f"    {u} pin {m:<2} threshold   "
                  f"{'1.65 V' if side == 1 else 'half of ' + sup2}, does not change")
            print(f"    {opto} pin 1 to 2     "
                  f"{'under 0.9 V, LED off' if level else 'about 1.1 V, LED on'}")
            print(f"  side {other}, OUT {n}")
            print(f"    {opto} pin 3 / {q} base  "
                  f"{'near 0 V' if level else 'about 0.65 V'}")
            print(f"    {q} collector     {'near ' + osup if level else 'under 0.3 V'}")
            print(f"    OUT {n}+            {hi if level else 'near 0 V'}")
            print(f"    OUT {n}-            {'near 0 V' if level else hi}")
        if ask("  Enter = next level, q = quit: ", a.sim) == "q":
            break
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", default="test",
                    choices=["test", "wiring", "monitor", "timing", "trace"])
    ap.add_argument("loop", nargs="?", type=int, choices=[1, 2, 3, 4],
                    help="loop number for trace")
    ap.add_argument("--v2", type=float, help="side 2 supply voltage, for the printed values")
    ap.add_argument("--rounds", type=int, default=8, help="pattern repeats per pass")
    ap.add_argument("--seconds", type=float, help="stop monitor after this long")
    ap.add_argument("--serial", help="FT232H serial number, if several are plugged in")
    ap.add_argument("--sim", nargs="?", const="", metavar="FAULT",
                    help="simulate; FAULT is stuck1:N stuck0:N swap:A,B nomove dead")
    a = ap.parse_args()
    if a.command == "trace" and a.loop is None:
        ap.error("trace needs a loop number, 1 to 4")
    if a.v2 is not None and not 5 <= a.v2 <= 32:
        ap.error("--v2 must be 5 to 32")
    if a.rounds < 1:
        ap.error("--rounds must be at least 1")
    if a.command == "wiring":
        show_wiring(PASSES[0], a.v2)
        return 0
    fault, a.sim = a.sim, a.sim is not None
    dev = None
    try:
        dev = SimBoard(fault) if a.sim else Ft232h(a.serial)
        good = {"test": cmd_test, "monitor": cmd_monitor, "trace": cmd_trace,
                "timing": lambda d, _: show_timing(d)}[a.command](dev, a)
        return 0 if good else 1
    except TestError as e:
        print(f"optotest: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print()
        return 130
    finally:
        if dev:
            dev.close()


if __name__ == "__main__":
    sys.exit(main())
