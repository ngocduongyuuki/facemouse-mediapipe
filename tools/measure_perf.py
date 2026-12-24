"""Đo CPU (%), RAM (MB), FPS và infer_ms của `app.py --dry-run` trong N giây (mặc định 300s = 5 phút)."""
import argparse
import csv
import ctypes
from ctypes import wintypes
import json
import os
import subprocess
import sys
import time
import urllib.request
import numpy as np

PROCESS_QUERY_INFORMATION = 0x0400
PROCESS_VM_READ = 0x0010
TH32CS_SNAPPROCESS = 0x00000002


class PROCESSENTRY32(ctypes.Structure):
    _fields_ = [
        ("dwSize", wintypes.DWORD),
        ("cntUsage", wintypes.DWORD),
        ("th32ProcessID", wintypes.DWORD),
        ("th32DefaultHeapID", ctypes.POINTER(ctypes.c_ulong)),
        ("th32ModuleID", wintypes.DWORD),
        ("cntThreads", wintypes.DWORD),
        ("th32ParentProcessID", wintypes.DWORD),
        ("pcPriClassBase", ctypes.c_long),
        ("dwFlags", wintypes.DWORD),
        ("szExeFile", ctypes.c_char * 260),
    ]


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _ft_to_sec(ft):
    return ((ft.dwHighDateTime << 32) | ft.dwLowDateTime) * 1e-7


def _descendant_pids(root_pid):
    snap = ctypes.windll.kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    children = {}
    pe = PROCESSENTRY32()
    pe.dwSize = ctypes.sizeof(pe)
    if ctypes.windll.kernel32.Process32First(snap, ctypes.byref(pe)):
        while True:
            children.setdefault(pe.th32ParentProcessID, []).append(pe.th32ProcessID)
            if not ctypes.windll.kernel32.Process32Next(snap, ctypes.byref(pe)):
                break
    ctypes.windll.kernel32.CloseHandle(snap)
    pids, q = [root_pid], [root_pid]
    while q:
        p = q.pop()
        for c in children.get(p, []):
            pids.append(c)
            q.append(c)
    return pids


def sample_tree(root_pid):
    cpu_tot, ram_tot = 0.0, 0.0
    for pid in _descendant_pids(root_pid):
        h = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, False, pid)
        if not h:
            continue
        try:
            ct, et, kt, ut = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
            ctypes.windll.kernel32.GetProcessTimes(h, ctypes.byref(ct), ctypes.byref(et), ctypes.byref(kt), ctypes.byref(ut))
            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(pmc)
            ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb)
            cpu_tot += _ft_to_sec(kt) + _ft_to_sec(ut)
            ram_tot += pmc.WorkingSetSize / (1024 * 1024)
        finally:
            ctypes.windll.kernel32.CloseHandle(h)
    return cpu_tot, ram_tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=int, default=300)
    ap.add_argument("--log", default="tools/perf_5min.csv")
    ap.add_argument("--out-json", help="Xuất kết quả tổng hợp ra file JSON")
    ap.add_argument("--out-csv", help="Xuất kết quả tổng hợp ra file CSV")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.log) or ".", exist_ok=True)
    proc = subprocess.Popen(
        [sys.executable, "app.py", "--dry-run", "--no-browser", "--log", args.log],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    ncpu = os.cpu_count() or 1
    cpus, rams, fps, inf, e2e = [], [], [], [], []
    try:
        time.sleep(8.0)
        prev = sample_tree(proc.pid)
        prev_t = time.perf_counter()
        t_end = prev_t + args.seconds
        while time.perf_counter() < t_end and proc.poll() is None:
            time.sleep(1.0)
            cur = sample_tree(proc.pid)
            now = time.perf_counter()
            if prev and cur and now > prev_t:
                d_cpu = cur[0] - prev[0]
                d_wall = now - prev_t
                cpus.append(100.0 * d_cpu / (d_wall * ncpu))
                rams.append(cur[1])
            try:
                st = json.loads(urllib.request.urlopen("http://127.0.0.1:5000/api/status", timeout=1).read())
                if st.get("fps", 0) > 0:
                    fps.append(float(st["fps"]))
                    inf.append(float(st["infer_ms"]))
                    if "e2e_ms" in st:
                        e2e.append(float(st["e2e_ms"]))
            except Exception:
                pass
            prev, prev_t = cur, now
    finally:
        for pid in reversed(_descendant_pids(proc.pid)):
            subprocess.run(["taskkill", "/F", "/PID", str(pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    summary = {"seconds": args.seconds, "samples": len(cpus), "ncpu": ncpu}
    print(f"Thời lượng đo: {args.seconds}s (mẫu={len(cpus)})")
    if cpus:
        summary["cpu_mean_pct"] = round(float(np.mean(cpus)), 2)
        summary["cpu_max_pct"] = round(float(np.max(cpus)), 2)
        summary["ram_mean_mb"] = round(float(np.mean(rams)), 1)
        summary["ram_max_mb"] = round(float(np.max(rams)), 1)
        print(f"CPU (% toàn hệ thống, {ncpu} luồng): mean={summary['cpu_mean_pct']:.2f}%, max={summary['cpu_max_pct']:.2f}%")
        print(f"RAM (Working Set MB): mean={summary['ram_mean_mb']:.1f} MB, max={summary['ram_max_mb']:.1f} MB")
    if fps:
        summary["fps_mean"] = round(float(np.mean(fps)), 2)
        summary["fps_max"] = round(float(np.max(fps)), 2)
        summary["infer_mean_ms"] = round(float(np.mean(inf)), 2)
        summary["infer_p95_ms"] = round(float(np.percentile(inf, 95)), 2)
        print(f"FPS: mean={summary['fps_mean']:.2f}, max={summary['fps_max']:.2f}")
        print(f"Infer (ms): mean={summary['infer_mean_ms']:.2f}, p95={summary['infer_p95_ms']:.2f}")
    if e2e:
        summary["e2e_mean_ms"] = round(float(np.mean(e2e)), 2)
        summary["e2e_p95_ms"] = round(float(np.percentile(e2e, 95)), 2)
        print(f"E2E nội bộ (ms): mean={summary['e2e_mean_ms']:.2f}, p95={summary['e2e_p95_ms']:.2f}")

    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
    if args.out_csv:
        os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
        with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(summary.keys()))
            w.writeheader()
            w.writerow(summary)


if __name__ == "__main__":
    main()
