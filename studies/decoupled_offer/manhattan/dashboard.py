"""Compact aggregate progress for the Manhattan runner. The caller owns terminal I/O."""

from collections import Counter
from datetime import datetime
import heapq
import math
import os
from pathlib import Path
import re
import shutil
from statistics import median
import subprocess
import sys


_previous_cpu = None
_analysis_anchor = None


def _duration(seconds):
    hours, seconds = divmod(max(0, int(seconds)), 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}"


def _number(row, field):
    return max(0, int(row.get(field) or 0))


def _simulation_eta(rows, now, workers):
    """Estimate wall time from observed work and queue pending runs on the first free worker."""
    rates, running, pending = [], [], []
    for row in rows:
        status = row["status"]
        if status == "error":
            continue
        # A tick scans the fleet and each initial request can search it again.
        # This is a work proxy, not a model of the optimizer's complexity.
        fleet = max(1, _number(row, "fleet"))
        ticks, requests = _number(row, "total"), _number(row, "requests")
        budget = fleet * (ticks + requests)
        if status == "pending":
            pending.append(budget)
            continue
        done = min(ticks, _number(row, "done"))
        work = fleet * (done + min(requests, _number(row, "processed")))
        active = status == "running"
        end = now if active else row.get("updated")
        start = row.get("started")
        elapsed = end - start if end is not None and start is not None else 0
        rate = None
        if elapsed > 0 and work and (not active or (done >= 3 and elapsed >= 15)):
            rate = elapsed / work
            rates.append(rate)
        if active:
            running.append((budget - work, rate))
    if not rates or not (running or pending):
        return None

    typical = median(rates)
    lanes = [remaining * (rate or typical) for remaining, rate in running]
    lanes.extend([0.0] * (max(1, workers) - len(lanes)))
    heapq.heapify(lanes)
    for budget in pending:
        heapq.heapreplace(lanes, lanes[0] + budget * typical)
    return max(lanes) or None


def _analysis_eta(key, now, terminal, total):
    """Only count completions witnessed after the analysis phase was first displayed."""
    global _analysis_anchor
    if _analysis_anchor is None or _analysis_anchor[0] != key or now < _analysis_anchor[1]:
        _analysis_anchor = (key, now, terminal)
    _, first, baseline = _analysis_anchor
    if terminal > baseline and now > first and terminal < total:
        return (now - first) * (total - terminal) / (terminal - baseline)
    return None


def _cpu_ticks():
    if sys.platform == "darwin":
        import ctypes
        lib = ctypes.CDLL(None)
        host = lib.mach_host_self()
        ticks = (ctypes.c_uint * 4)()
        count = ctypes.c_uint(4)
        try:
            # HOST_CPU_LOAD_INFO returns user, system, idle and nice ticks.
            if lib.host_statistics(host, 3, ticks, ctypes.byref(count)):
                raise OSError("host_statistics failed")
        finally:
            lib.mach_port_deallocate(ctypes.c_uint.in_dll(lib, "mach_task_self_"), host)
        return sum(ticks), ticks[2]
    with open("/proc/stat") as stream:
        # Guest time is already included in user and nice. Count I/O wait as idle.
        fields = [int(x) for x in stream.readline().split()[1:9]]
    return sum(fields), sum(fields[3:5])


def _cpu_usage():
    global _previous_cpu
    previous = _previous_cpu
    try:
        total, idle = _previous_cpu = _cpu_ticks()
    except (OSError, ValueError, AttributeError):
        return "—"
    if previous is None or total <= previous[0]:
        return "采样中"
    fraction = 1 - (idle - previous[1]) / (total - previous[0])
    return f"{min(1, max(0, fraction)):.1%}"


def _memory():
    """Return available and total RAM, used and total swap, all in bytes."""
    if sys.platform == "darwin":
        def read(*cmd):
            return subprocess.check_output(cmd, text=True, timeout=1, stderr=subprocess.DEVNULL)

        page_size = os.sysconf("SC_PAGE_SIZE")
        size = os.sysconf("SC_PHYS_PAGES") * page_size
        pages = dict(re.findall(r"^Pages (\w+):\s+(\d+)", read("/usr/bin/vm_stat"), re.MULTILINE))
        available = (int(pages["free"]) + int(pages["inactive"])) * page_size
        try:
            swap = read("/usr/sbin/sysctl", "-n", "vm.swapusage")
            total, used = [float(v) * 2**20 for v in re.findall(r"(?:total|used)\s*=\s*([\d.]+)M", swap)]
        except (OSError, ValueError, subprocess.SubprocessError):
            # Restricted macOS sessions may permit RAM statistics without swap access.
            total = used = None
        return available, size, used, total
    with open("/proc/meminfo") as stream:
        info = {k.rstrip(":"): int(value) * 1024 for k, value, *_ in map(str.split, stream)}
    return info["MemAvailable"], info["MemTotal"], info["SwapTotal"] - info["SwapFree"], info["SwapTotal"]


def _machine(output):
    try:
        load = " / ".join(f"{avg:.1f}" for avg in os.getloadavg())
    except (OSError, AttributeError):
        load = "—"
    try:
        available, total, used, swap = _memory()
        ram = f"{available / 2**30:.1f}/{total / 2**30:.1f} GiB"
        swap_usage = f"{used / 2**30:.1f}/{swap / 2**30:.1f} GiB" if swap else "未启用"
        if swap is None:
            swap_usage = "—"
    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
        ram = swap_usage = "—"
    try:
        free = shutil.disk_usage(output).free
        disk = f"{free / 2**40:.2f} TiB" if free >= 2**40 else f"{free / 2**30:.1f} GiB"
    except OSError:
        disk = "—"
    return (f"CPU {_cpu_usage()}（{os.cpu_count() or '—'} 线程）  负载（1/5/15 分钟） {load}",
            f"内存可用 {ram}   交换区已用 {swap_usage}   磁盘可用 {disk}")


def render(rows, started, now, workers, phase, output: Path) -> str:
    """Render one aggregate screen. All timestamps are wall-clock seconds on this host."""
    counts = Counter(row["status"] for row in rows)
    n = len(rows)
    analyzed = counts["pass"] + counts["review"]
    simulated = analyzed + counts["simulated"] + counts["analyzing"]
    terminal = analyzed + counts["error"]
    done, total, processed, requests = (
        sum(_number(r, key) for r in rows) for key in ("done", "total", "processed", "requests"))

    if phase == "simulation":
        stage, active, queued = "仿真", counts["running"], counts["pending"]
        fraction = done / total if total else 0
        eta = _simulation_eta(rows, now, workers)
    elif phase == "analysis":
        stage, active, queued = "分析", counts["analyzing"], counts["simulated"]
        fraction = analyzed / max(1, n - counts["error"])
        eta = _analysis_eta((started, str(output)), now, terminal, n)
    elif phase == "finished":
        stage, active, queued = "全程", 0, 0
        fraction = terminal / max(1, n)
        eta = None
    else:
        raise ValueError(f"Unknown phase {phase}")

    fraction = min(1.0, fraction)
    filled = int(24 * fraction)
    bar = "█" * filled + "·" * (24 - filled)
    status = "最终汇总" if phase == "finished" else f"{stage}中   运行 {active}   排队 {queued}"
    if phase == "finished":
        estimate = f"结束于 {datetime.fromtimestamp(now).astimezone():%Y-%m-%d %H:%M:%S %Z}"
    elif eta is None or fraction == 1:
        estimate = f"{stage}剩余时间估算中" if fraction < 1 else f"{stage}收尾中"
    else:
        finish = datetime.fromtimestamp(now + eta).astimezone()
        estimate = f"{stage}剩余约 {_duration(math.ceil(eta))}   预计{stage}结束 {finish:%Y-%m-%d %H:%M %Z}"

    return "\n".join((
        f"曼哈顿全天实验   {status}   并发 {workers}   已结束 {terminal}/{n}",
        f"{stage}总进度  [{bar}]  {fraction:6.2%}",
        f"仿真完成 {simulated}/{n}   分析完成 {analyzed}/{n}   通过 {counts['pass']}   "
        f"待复核 {counts['review']}   异常 {counts['error']}",
        f"仿真批次 {done:,}/{total:,}   处理请求 {processed:,}/{requests:,}",
        f"已用 {_duration(now - started)}   {estimate}",
        *_machine(output),
    ))
