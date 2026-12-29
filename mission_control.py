"""Local read-only LLM Hardware Visualizer. Python standard library only."""
from __future__ import annotations

import argparse
import csv
import ctypes
import datetime as dt
import http.server
import io
import json
import math
import os
import pathlib
import re
import shutil
import struct
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
import webbrowser
import unittest

ROOT = pathlib.Path(__file__).resolve().parent
MODELS_ROOT = None
STORAGE_PATH = pathlib.Path.home()
LEGACY_ROUTERS = False
INTERVAL = 2
LOCK = threading.Lock()
STOP = threading.Event()
SNAPSHOT = {"gpu": None, "host": None, "runtimes": None, "direct_llama": None,
            "cooling": None, "errors": {}}
GPU_FIELDS = "name,memory.total,memory.used,memory.free,memory.reserved,utilization.gpu,utilization.memory,temperature.gpu,power.draw,fan.speed,clocks.sm"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def finite(value):
    try:
        v = float(value)
        return v if math.isfinite(v) and v >= 0 else None
    except (ValueError, TypeError):
        return None


def update(key, value, error=None):
    with LOCK:
        if value is not None:
            SNAPSHOT[key] = value
        if error:
            SNAPSHOT["errors"][key] = {"at": now(), "reason": error}
        else:
            SNAPSHOT["errors"].pop(key, None)


def command(args, timeout=5):
    return subprocess.run(args, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=timeout, check=True,
                          creationflags=NO_WINDOW).stdout


def parse_pcie(text):
    for line in text.splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[0] == "0":
            return finite(fields[1]), finite(fields[2])
    return None, None


def parse_gpu(text):
    row = next(csv.reader(io.StringIO(text)))
    if len(row) != len(GPU_FIELDS.split(",")):
        raise ValueError("invalid NVIDIA sample")
    v = [x.strip() for x in row]
    data = dict(zip(GPU_FIELDS.split(","), [v[0]] + [finite(x) for x in v[1:]]))
    return {
        "at": now(), "source": "NVIDIA SMI", "name": data["name"],
        "total_mib": data["memory.total"], "used_mib": data["memory.used"],
        "free_mib": data["memory.free"], "reserved_mib": data["memory.reserved"],
        "util_pct": data["utilization.gpu"], "memory_activity_pct": data["utilization.memory"],
        "temp_c": data["temperature.gpu"], "power_w": data["power.draw"],
        "fan_pct": data["fan.speed"], "clock_mhz": data["clocks.sm"],
        "rx_mb_s": None, "tx_mb_s": None, "pcie_at": None,
    }


def gpu_collector():
    while not STOP.is_set():
        t = time.monotonic()
        try:
            gpu = parse_gpu(command(["nvidia-smi", "-i", "0", "--query-gpu=" + GPU_FIELDS,
                                    "--format=csv,noheader,nounits"]))
            try:
                gpu["rx_mb_s"], gpu["tx_mb_s"] = parse_pcie(
                    command(["nvidia-smi", "dmon", "-i", "0", "-s", "t", "-c", "1"]))
                gpu["pcie_at"] = now()
            except (OSError, subprocess.SubprocessError):
                pass
            update("gpu", gpu)
        except (OSError, subprocess.SubprocessError, ValueError, StopIteration):
            update("gpu", None, "NVIDIA device sample unavailable")
        STOP.wait(max(0.2, INTERVAL - (time.monotonic() - t)))


class MemoryStatus(ctypes.Structure):
    _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                ("total", ctypes.c_ulonglong), ("available", ctypes.c_ulonglong),
                ("page_total", ctypes.c_ulonglong), ("page_available", ctypes.c_ulonglong),
                ("virtual_total", ctypes.c_ulonglong), ("virtual_available", ctypes.c_ulonglong),
                ("extended_available", ctypes.c_ulonglong)]


def memory_status():
    try:
        m = MemoryStatus()
        m.length = ctypes.sizeof(m)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            return m.total / 2**20, m.available / 2**20
    except (AttributeError, OSError):
        pass
    return None, None


# One persistent, hidden child for Windows counters, not a new process per sample.
# Command line strings are inspected only inside the child for approved llama-server
# model filename/context/offload flags; raw command lines never leave it.
WINDOWS_QUERY = r"""
$ErrorActionPreference='Continue'
$ProgressPreference='SilentlyContinue'
[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new($false)
$paths=@('\Memory\Available MBytes','\Processor(_Total)\% Processor Time',
  '\PhysicalDisk(_Total)\Disk Read Bytes/sec','\PhysicalDisk(_Total)\Disk Write Bytes/sec')
# A continuous wildcard query can retain the initial PID instance set.
# Re-expand GPU Process Memory in an independent bounded gauge query every
# process refresh, rather than continuing to sample exited PIDs indefinitely.
$gpuPaths=@('\GPU Process Memory(*)\Dedicated Usage','\GPU Process Memory(*)\Shared Usage')
$pathsOk=@()
foreach($p in $paths){try{Get-Counter -Counter $p -MaxSamples 1 -ErrorAction Stop | Out-Null; $pathsOk += $p}catch{}}
if(!$pathsOk.Count){exit 2}
$i=0
$lastProcesses=@()
$lastListeners=@()
$lastGpuSamples=@()
$gpuProcessAt=$null
Get-Counter -Counter $pathsOk -SampleInterval 2 -Continuous -ErrorAction SilentlyContinue | ForEach-Object {
  $samples=@()
  foreach($s in $_.CounterSamples){
    if($s.Status -ne 0 -and $s.Status -ne 1){continue}
    $key=$null; $p=$s.Path.ToLowerInvariant()
    if($p.EndsWith('\available mbytes')){$key='ram_available_mib'}
    elseif($p.EndsWith('\% processor time')){$key='cpu_percent'}
    elseif($p.EndsWith('\disk read bytes/sec')){$key='disk_read_bytes_s'}
    elseif($p.EndsWith('\disk write bytes/sec')){$key='disk_write_bytes_s'}
    if($key){$samples+=@{key=$key;instance=$s.InstanceName;value=$s.CookedValue}}
  }
  if(($i % 4) -eq 0){
    $lastGpuSamples=@()
    $gpuProcessAt=$null
    try{
      $gpuCounter=Get-Counter -Counter $gpuPaths -MaxSamples 1 -ErrorAction Stop
      foreach($s in $gpuCounter.CounterSamples){
        if($s.Status -ne 0 -and $s.Status -ne 1){continue}
        $key=$null; $p=$s.Path.ToLowerInvariant()
        if($p.EndsWith('\dedicated usage')){$key='dedicated'}
        elseif($p.EndsWith('\shared usage')){$key='shared'}
        if($key){$lastGpuSamples+=@{key=$key;instance=$s.InstanceName;value=$s.CookedValue}}
      }
      $gpuProcessAt=[DateTime]::UtcNow.ToString('o')
    }catch{}
    $lastProcesses=@()
    $procs=@(Get-Process -ErrorAction SilentlyContinue | Where-Object {$_.ProcessName -match 'llama|ollama|basalt|hermes|unsloth|comfy|anythingllm|python|node|cloudroom'})
    foreach($p in $procs){
      $row=[ordered]@{pid=$p.Id;name=$p.ProcessName;ws_mib=[math]::Round($p.WorkingSet64/1MB,2)}
      try{$row.started=$p.StartTime.ToUniversalTime().ToString('o')}catch{}
      if($p.ProcessName -eq 'llama-server'){
        try{
          $cmd=(Get-CimInstance Win32_Process -Filter "ProcessId=$($p.Id)" -OperationTimeoutSec 3 -ErrorAction Stop).CommandLine
          if($cmd -match '(?i)(?:^|\s)(?:-m|--model)(?:\s+|=)(?:"([^"]+)"|([^\s]+))'){
            $file=if($Matches[1]){$Matches[1]}else{$Matches[2]}
            if($file -match '(?i)\.gguf$'){$row.model_path=$file}
          }
          if($cmd -match '(?i)(?:^|\s)(?:-c|--ctx-size)(?:\s+|=)(\d+)'){$row.context_requested=[long]$Matches[1]}
          if($cmd -match '(?i)(?:^|\s)(?:-ngl|--n-gpu-layers|--gpu-layers)(?:\s+|=)(auto|all|\d+)'){$row.gpu_layers_requested=$Matches[1]}
          $row.metrics_enabled=($cmd -match '(?i)(?:^|\s)--metrics(?:\s|$)')
          $row.router_mode=($cmd -match '(?i)(?:^|\s)--models-(?:dir|preset|max|autoload|memory-margin)(?:\s|=|$)')
        }catch{}
      }
      $lastProcesses+=$row
    }
    $lastListeners=@()
    try{
      $llamaIds=@($procs | Where-Object ProcessName -eq 'llama-server' | Select-Object -ExpandProperty Id)
      if($llamaIds.Count){
        $lastListeners=@(Get-NetTCPConnection -State Listen -ErrorAction Stop |
          Where-Object {($llamaIds -contains $_.OwningProcess) -and ($_.LocalAddress -in @('127.0.0.1','0.0.0.0','::','::1'))} |
          Select-Object @{N='pid';E={$_.OwningProcess}},@{N='port';E={$_.LocalPort}},@{N='address';E={$_.LocalAddress}})
      }
    }catch{}
  }
  $i++
  @{at=[DateTime]::UtcNow.ToString('o');samples=@($samples)+@($lastGpuSamples);gpu_process_at=$gpuProcessAt;processes=$lastProcesses;listeners=$lastListeners} | ConvertTo-Json -Compress -Depth 5
}
"""


def make_model_path(value):
    # Only the explicitly identified GGUF under the user's model directory.
    if MODELS_ROOT is None or not isinstance(value, str) or len(value) > 1024:
        return None
    try:
        p = pathlib.Path(value)
        if not p.is_absolute() or p.suffix.lower() != ".gguf":
            return None
        p = p.resolve()
        p.relative_to(MODELS_ROOT.resolve())
        return p if p.is_file() else None
    except (OSError, ValueError):
        return None


GGUF_FORMATS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i",
                6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
HEADER_LIMIT = 128 * 1024 * 1024
MODEL_CACHE = {}


def gguf_metadata(path):
    # Read only bounded header metadata; never tensors. Skip tokenizer arrays.
    with path.open("rb") as f:
        limit = min(path.stat().st_size, HEADER_LIMIT)

        def read(n):
            if n < 0 or f.tell() + n > limit:
                raise ValueError("header limit")
            b = f.read(n)
            if len(b) != n:
                raise ValueError("truncated GGUF")
            return b

        def number(fmt):
            return struct.unpack("<" + fmt, read(struct.calcsize("<" + fmt)))[0]

        def skip(n):
            if n < 0 or f.tell() + n > limit:
                raise ValueError("header limit")
            f.seek(n, 1)

        def string(keep=False):
            n = number("Q")
            if keep and n <= 4096:
                return read(n).decode("utf-8", "replace")
            skip(n)
            return None

        def value(t, keep=False):
            if t in GGUF_FORMATS:
                return number(GGUF_FORMATS[t])
            if t == 8:
                return string(keep)
            if t == 9:
                subtype, count = number("I"), number("Q")
                if count > 2_000_000:
                    raise ValueError("array limit")
                if subtype in GGUF_FORMATS:
                    skip(count * struct.calcsize("<" + GGUF_FORMATS[subtype]))
                elif subtype == 8:
                    for _ in range(count):
                        string()
                else:
                    raise ValueError("unsupported metadata array")
                return None
            raise ValueError("unknown metadata type")

        if read(4) != b"GGUF" or number("I") not in (2, 3):
            raise ValueError("unsupported GGUF")
        number("Q")  # tensor count, metadata never reads tensor payload
        count = number("Q")
        if count > 100_000:
            raise ValueError("metadata item limit")
        kept = {}
        for _ in range(count):
            key = string(True)
            kind = number("I")
            keep = bool(key and (key in {"general.architecture", "general.name", "general.size_label"}
                                  or key.endswith((".expert_count", ".expert_used_count",
                                                   ".context_length", ".block_count"))))
            v = value(kind, keep)
            if keep and isinstance(v, (int, str)):
                kept[key] = v
        arch = kept.get("general.architecture")
        experts = kept.get(f"{arch}.expert_count")
        return {
            "architecture": arch, "name": kept.get("general.name") or path.name,
            "experts": experts, "active_experts_per_token": kept.get(f"{arch}.expert_used_count"),
            "layers": kept.get(f"{arch}.block_count"),
            "advertised_context": kept.get(f"{arch}.context_length"),
            "size_mib": round(path.stat().st_size / 2**20, 1),
            "type": "MoE" if isinstance(experts, int) and experts > 1 else
                    "Dense" if experts == 1 else "Unconfirmed (no expert count)",
            "source": "GGUF header (static metadata)",
        }


def describe_model(row):
    path = make_model_path(row.get("model_path"))
    if not path:
        return None
    try:
        key = (str(path), path.stat().st_mtime_ns)
        if key not in MODEL_CACHE:
            if len(MODEL_CACHE) >= 32:
                MODEL_CACHE.clear()
            try:
                MODEL_CACHE[key] = gguf_metadata(path)
            except (OSError, ValueError, struct.error, OverflowError):
                MODEL_CACHE[key] = {"name": path.name, "size_mib": path.stat().st_size / 2**20,
                                    "type": "Unknown", "source": "File metadata only"}
        # Return no absolute path from process arguments to browser.
        return dict(MODEL_CACHE[key])
    except OSError:
        return None


def normalise_host(frame):
    total, avail = memory_status()
    disk = None
    try:
        s = shutil.disk_usage(STORAGE_PATH)
        disk = {"total_bytes": s.total, "free_bytes": s.free, "scope": STORAGE_PATH.drive or "Selected volume"}
    except OSError:
        pass
    result = {"at": now(), "source": "Windows performance counters",
              "ram_total_mib": total, "ram_available_mib": avail,
              "cpu_percent": None, "disk_read_bytes_s": None, "disk_write_bytes_s": None,
              "storage": disk, "processes": [], "gpu_processes": [], "llama_listeners": [],
              "gpu_process_at": frame.get("gpu_process_at")}
    allocations = {}
    for s in frame.get("samples", []):
        k, v = s.get("key"), finite(s.get("value"))
        if v is None:
            continue
        if k in ("ram_available_mib", "cpu_percent", "disk_read_bytes_s", "disk_write_bytes_s"):
            result[k] = v
        elif k in ("dedicated", "shared"):
            name = s.get("instance") or ""
            match = re.match(r"^pid_(\d+)_luid_(.+)$", name, re.I)
            if match:
                pid, adapter = int(match[1]), match[2]
                entry = allocations.setdefault((pid, adapter), {"pid": pid, "adapter": adapter,
                    "dedicated_mib": None, "shared_mib": None})
                entry[k + "_mib"] = v / 2**20
    for p in frame.get("processes", []):
        if not isinstance(p.get("pid"), int):
            continue
        safe = {k: p[k] for k in ("pid", "name", "started", "ws_mib",
                                   "context_requested", "gpu_layers_requested", "metrics_enabled",
                                   "router_mode") if k in p}
        safe["model"] = describe_model(p)
        result["processes"].append(safe)
    lookup = {x["pid"]: x for x in result["processes"]}
    for x in frame.get("listeners", []):
        p = lookup.get(x.get("pid"))
        if p and p.get("name") == "llama-server" and p.get("started") and type(x.get("port")) is int and 1 <= x["port"] <= 65535:
            if x.get("address") in ("127.0.0.1", "0.0.0.0"):
                result["llama_listeners"].append({"pid": x["pid"], "port": x["port"], "started": p["started"]})
    for entry in allocations.values():
        p = lookup.get(entry["pid"])
        if p:
            entry.update(name=p.get("name"), started=p.get("started"), ws_mib=p.get("ws_mib"),
                         model=p.get("model"), context_requested=p.get("context_requested"),
                         gpu_layers_requested=p.get("gpu_layers_requested"))
    result["gpu_processes"] = sorted(allocations.values(),
        key=lambda x: x.get("dedicated_mib") or 0, reverse=True)[:40]
    return result


CHILD = None


def host_collector():
    global CHILD
    while not STOP.is_set():
        try:
            CHILD = subprocess.Popen(["powershell.exe", "-NoProfile", "-NonInteractive",
                                      "-Command", WINDOWS_QUERY],
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     text=True, encoding="utf-8", errors="replace",
                                     bufsize=1, creationflags=NO_WINDOW)
            for line in CHILD.stdout:
                if STOP.is_set():
                    break
                try:
                    frame = json.loads(line)
                    if isinstance(frame, dict):
                        update("host", normalise_host(frame))
                except (ValueError, OSError, TypeError, KeyError):
                    continue
            if not STOP.is_set():
                update("host", None, "Windows counter stream unavailable")
        except OSError:
            update("host", None, "Windows counter stream unavailable")
        finally:
            if CHILD is not None and CHILD.poll() is None:
                CHILD.terminate()  # only dashboard's own child
            CHILD = None
        STOP.wait(15)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def get_metadata_response(port, path):
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method="GET")
        with opener.open(req, timeout=2) as r:
            data = r.read(1024 * 1024 + 1)
            if len(data) > 1024 * 1024:
                return None, r.status
            val = json.loads(data)
            return (val if isinstance(val, dict) else None), r.status
    except urllib.error.HTTPError as exc:
        return None, exc.code
    except (OSError, ValueError, urllib.error.URLError):
        return None, None


def get_metadata(port, path):
    return get_metadata_response(port, path)[0]


def runtime_collector():
    endpoints = (("Ollama", 11434, "/api/ps"),)
    if LEGACY_ROUTERS:
        endpoints += (("Unified", 18089, "/health"), ("Basalt", 18085, "/health"), ("Loyal", 18087, "/health"))
    while not STOP.is_set():
        rows, models = [], []
        for name, port, path in endpoints:
            if STOP.is_set():
                break
            data = get_metadata(port, path)
            expected = {"Unified": "unified-local-gpu-router", "Basalt": "basalt-unified-router",
                        "Loyal": "loyal-patched-cuda-v1"}
            if isinstance(data, dict):
                if name in expected and data.get("service") != expected[name]:
                    data = None
                elif name == "Ollama" and not isinstance(data.get("models"), list):
                    data = None
            rows.append({"name": name, "port": port, "state": "observed" if data is not None else "unavailable",
                         "at": now()})
            if data is None:
                continue
            if name == "Ollama":
                for m in data.get("models", []):
                    if not isinstance(m, dict):
                        continue
                    size, gpu = finite(m.get("size")), finite(m.get("size_vram"))
                    model_name = m.get("name") or m.get("model")
                    if not isinstance(model_name, str):
                        continue
                    models.append({"name": model_name, "runtime": name,
                        "state": "loaded", "size_mib": size / 2**20 if size is not None else None,
                        "vram_mib": gpu / 2**20 if gpu is not None else None,
                        "remainder_mib": (size - gpu) / 2**20 if size is not None and gpu is not None and size >= gpu else None,
                        "context": finite(m.get("context_length")), "source": "/api/ps runtime-reported allocation",
                        "type": "Unknown"})
            elif name == "Basalt":
                for m in data.get("models", []):
                    if not isinstance(m, dict):
                        continue
                    status = m.get("status")
                    status = status.get("value") if isinstance(status, dict) else status
                    if status in ("loaded", "loading"):
                        models.append({"name": str(m.get("id", "Unknown")), "runtime": name,
                                       "state": status, "context": finite(m.get("context_length") or data.get("context_length")),
                                       "source": "Basalt health (resident state only)", "type": "Unknown"})
            elif name == "Loyal" and data.get("loaded"):
                models.append({"name": str(data.get("model", "Loyal")), "runtime": name,
                    "state": "active" if data.get("active") else "loaded",
                    "context": finite(data.get("context_length")), "source": "Loyal health", "type": "Unknown"})
            elif name == "Unified":
                rows[-1]["active"] = str(data.get("active"))[:200] if data.get("active") else None
                rows[-1]["uncertain"] = bool(data.get("uncertain"))
        update("runtimes", {"at": now(), "services": rows, "models": models})
        STOP.wait(15)


def read_llama_metrics(port):
    """Only called for an already listening, identified non-router process
    with --metrics explicitly enabled. Never add model/autoload parameters."""
    allowed = {"llamacpp:requests_processing": "processing",
               "llamacpp:requests_deferred": "queued",
               "llamacpp:predicted_tokens_seconds": "decode_tps",
               "llamacpp:prompt_tokens_seconds": "prefill_tps",
               "llamacpp:tokens_predicted_total": "decoded_total"}
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
        with opener.open(f"http://127.0.0.1:{port}/metrics", timeout=1.5) as r:
            raw = r.read(256 * 1024 + 1)
            if len(raw) > 256 * 1024:
                return {}
        result = {}
        for line in raw.decode("utf-8", "replace").splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[0] in allowed:
                v = finite(parts[1])
                if v is not None:
                    result[allowed[parts[0]]] = v
        return result
    except (OSError, urllib.error.URLError):
        return {}


def effective_allocation(row):
    """Current effective allocations, never theoretical min/max."""
    memory = row.get("memory")
    effective = memory.get("effective") if isinstance(memory, dict) else None
    if not isinstance(effective, dict) or not isinstance(effective.get("devices"), list):
        return {}
    totals = {"gpu": {"model": 0., "context": 0., "compute": 0.},
              "host": {"model": 0., "context": 0., "compute": 0.}}
    seen = set()
    for d in effective["devices"]:
        if not isinstance(d, dict):
            return {}
        kind = d.get("kind")
        scope = "host" if kind == "host" else "gpu" if kind == "device" and re.fullmatch(r"CUDA\d+", str(d.get("name"))) else None
        if scope is None:
            return {}  # unknown adapter accounting
        seen.add(scope)
        for key in totals[scope]:
            v = finite(d.get(key))
            if v is None:
                return {}
            totals[scope][key] += v / 2**20
    if not seen:
        return {}
    gpu, host = totals["gpu"], totals["host"]
    return {"vram_mib": gpu["model"], "remainder_mib": host["model"],
            "size_mib": gpu["model"] + host["model"], "allocation_kind": "weights",
            "gpu_kv_mib": gpu["context"], "host_kv_mib": host["context"],
            "gpu_compute_mib": gpu["compute"], "host_compute_mib": host["compute"],
            "context": finite(effective.get("n_ctx"))}


def llama_catalogue_models(payload, proc, metrics):
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        return []
    output = []
    rows = payload["data"]
    for row in rows[:64]:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str):
            continue
        status = row.get("status")
        status = status.get("value") if isinstance(status, dict) else status
        if status not in ("loaded", "ready", "loading"):
            # Single pinned worker with explicit -m; its catalogue is not a
            # router list. Treat identity as observed, residency still unknown.
            if status is None and len(rows) == 1 and proc.get("model") and proc.get("router_mode") is False:
                status = "process observed"
            else:
                continue
        name = row["id"]
        if "\\" in name or re.match(r"^[A-Za-z]:/", name):
            name = name.replace("\\", "/").rsplit("/", 1)[-1]
        model = {"name": name[:250], "runtime": "llama.cpp", "pid": proc["pid"],
                 "state": "active" if metrics.get("processing", 0) > 0 else status,
                 "type": (proc.get("model") or {}).get("type", "Architecture unconfirmed"),
                 "source": "llama-server catalogue (read-only)",
                 "context_requested": proc.get("context_requested"),
                 "max_context": (proc.get("model") or {}).get("advertised_context"),
                 "metrics": metrics}
        if status in ("loaded", "ready"):
            allocation = effective_allocation(row)
            if allocation:
                model.update(allocation)
                model["source"] = "llama-server effective model allocation"
        output.append(model)
    return output


def direct_llama_collector():
    # Only existing local listeners reported by Windows for llama-server.exe.
    # No scanning, no token discovery, no model-specific endpoints or POST.
    while not STOP.is_set():
        with LOCK:
            host = SNAPSHOT.get("host") or {}
        data = []
        services = []
        try:
            age = (dt.datetime.now(dt.timezone.utc) - dt.datetime.fromisoformat(host.get("at", ""))).total_seconds()
        except (TypeError, ValueError):
            age = 999
        if age < 12:
            processes = {p["pid"]: p for p in host.get("processes", [])}
            visited = set()
            for listener in host.get("llama_listeners", [])[:6]:
                if STOP.is_set():
                    break
                port, pid = listener["port"], listener["pid"]
                proc = processes.get(pid)
                if port in visited or not proc or proc.get("started") != listener.get("started"):
                    continue
                visited.add(port)
                # /models is the documented catalogue; /v1/models is its
                # compatible fallback. Neither names or triggers a model.
                catalogue, status = get_metadata_response(port, "/models")
                if status not in (401, 403) and (not isinstance(catalogue, dict) or not isinstance(catalogue.get("data"), list)):
                    catalogue, status = get_metadata_response(port, "/v1/models")
                if status in (401, 403):
                    services.append({"name": f"llama.cpp PID {pid}", "port": port,
                                     "state": "auth_required", "http_status": status, "at": now()})
                    continue
                if not isinstance(catalogue, dict) or not isinstance(catalogue.get("data"), list):
                    continue
                metrics = {}
                if proc.get("metrics_enabled") is True and proc.get("router_mode") is False and len(catalogue["data"]) == 1:
                    metrics = read_llama_metrics(port)
                services.append({"name": f"llama.cpp PID {pid}", "port": port,
                                 "state": "observed", "at": now(), "metrics": metrics})
                data.extend(llama_catalogue_models(catalogue, proc, metrics))
        update("direct_llama", {"at": now(), "models": data, "services": services})
        STOP.wait(5)


# Only query already-exposed WMI sensor namespaces; do not initialise a fan
# controller, install a driver, change a curve, or access undocumented CAM APIs.
COOLING_QUERY = r"""
$ErrorActionPreference='SilentlyContinue'
[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new($false)
$rows=@()
foreach($ns in @('root\LibreHardwareMonitor','root\OpenHardwareMonitor')){
  try{
    $sensors=@(Get-CimInstance -Namespace $ns -ClassName Sensor -Filter "SensorType='Fan'" -OperationTimeoutSec 2 -ErrorAction Stop)
    foreach($s in $sensors){
      $name=[string]$s.Name
      if($name -match '(?i)(kraken|nzxt|aio|radiator)' -and $name -notmatch '(?i)(pump|gpu)' -and $null -ne $s.Value){
        $rows+=@{name=$name;rpm=[double]$s.Value;source=$ns}
      }
    }
  }catch{}
}
@{sensors=$rows} | ConvertTo-Json -Compress -Depth 3
"""


def cooling_collector():
    while not STOP.is_set():
        try:
            data = json.loads(command(["powershell.exe", "-NoProfile", "-NonInteractive",
                                       "-Command", COOLING_QUERY], timeout=9))
            sensors = [{"name": str(x["name"])[:100], "rpm": finite(x["rpm"]),
                        "source": str(x["source"])[:80]}
                       for x in data.get("sensors", []) if finite(x.get("rpm")) is not None]
            update("cooling", {"at": now(), "sensors": sensors[:8],
                               "state": "observed" if sensors else "sensor_unavailable"})
        except (OSError, ValueError, subprocess.SubprocessError, TypeError, KeyError):
            update("cooling", {"at": now(), "sensors": [], "state": "sensor_unavailable"})
        STOP.wait(20)


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        allowed_hosts = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
        if self.headers.get("Host") not in allowed_hosts:
            self.send_error(403)
            return
        if self.path == "/api/telemetry":
            with LOCK:
                body = json.dumps({"schema": "mission-control-v1", "served_at": now(), **SNAPSHOT},
                                  allow_nan=False).encode()
            mime = "application/json; charset=utf-8"
        else:
            files = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
                     "/style.css": ("style.css", "text/css")}
            if self.path not in files:
                self.send_error(404)
                return
            name, mime = files[self.path]
            body = (ROOT / name).read_bytes()
            mime += "; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        pass


class Tests(unittest.TestCase):
    def test_effective_split(self):
        M = 2**20
        row = {"memory": {"effective": {"n_ctx": 4096, "devices": [
            {"kind": "device", "name": "CUDA0", "model": 10000*M, "context": 1024*M, "compute": 512*M},
            {"kind": "host", "name": "CPU", "model": 4000*M, "context": 128*M, "compute": 64*M}]}}}
        split = effective_allocation(row)
        self.assertEqual(split["vram_mib"], 10000)
        self.assertEqual(split["remainder_mib"], 4000)
        self.assertEqual(split["gpu_kv_mib"], 1024)
        self.assertEqual(split["host_compute_mib"], 64)
        self.assertEqual(split["context"], 4096)
        self.assertEqual(effective_allocation({"memory": {"min": row["memory"]["effective"]}}), {})
        row["memory"]["effective"]["devices"][0]["name"] = "unknown"
        self.assertEqual(effective_allocation(row), {})

    def test_catalogue_no_invented_residency(self):
        proc = {"pid": 77, "model": {"type": "MoE"}, "router_mode": False}
        rows = {"data": [{"id": "example", "status": "loading"}]}
        model = llama_catalogue_models(rows, proc, {})[0]
        self.assertEqual(model["state"], "loading")
        self.assertNotIn("vram_mib", model)
        rows["data"][0]["status"] = "unloaded"
        self.assertEqual(llama_catalogue_models(rows, proc, {}), [])
        rows["data"][0]["status"] = "loaded"
        self.assertEqual(llama_catalogue_models(rows, proc, {"processing": 1})[0]["state"], "active")

    def test_gpu(self):
        sample = parse_gpu("RTX 5080, 16303, 14067, 1911, 326, 0, 0, 35.57, 104.56, 0, 2947")
        self.assertEqual(sample["fan_pct"], 0)
        self.assertEqual(sample["used_mib"], 14067)
        self.assertEqual(parse_pcie("# gpu rxpci txpci\n0 810 83"), (810, 83))
        self.assertEqual(parse_pcie("0 - -"), (None, None))

    def test_unknown_values(self):
        for x in ("N/A", None, "nan", "-1", "inf"):
            self.assertIsNone(finite(x))

    def test_no_external_paths(self):
        self.assertIsNone(make_model_path("other.gguf"))
        self.assertIsNone(make_model_path("C:/secret.gguf"))

    def test_api_fixed_routes(self):
        self.assertEqual(NoRedirect().redirect_request(None, None, 302, None, None, "https://example.com"), None)

    def test_gguf_header(self):
        def string(x):
            b = x.encode("utf-8")
            return struct.pack("<Q", len(b)) + b
        meta = [("general.architecture", 8, string("testmoe")),
                ("testmoe.expert_count", 4, struct.pack("<I", 64)),
                ("testmoe.expert_used_count", 4, struct.pack("<I", 4)),
                ("testmoe.context_length", 4, struct.pack("<I", 131072)),
                ("tokenizer.example", 9, struct.pack("<IQ", 8, 2) + string("a") + string("bb"))]
        content = b"GGUF" + struct.pack("<IQQ", 3, 0, len(meta))
        for key, typ, value in meta:
            content += string(key) + struct.pack("<I", typ) + value
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "fixture.gguf"
            path.write_bytes(content)
            model = gguf_metadata(path)
            self.assertEqual(model["type"], "MoE")
            self.assertEqual(model["experts"], 64)
            self.assertEqual(model["active_experts_per_token"], 4)
            self.assertEqual(model["advertised_context"], 131072)


def main():
    global MODELS_ROOT, STORAGE_PATH, LEGACY_ROUTERS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18100)
    parser.add_argument("--open", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--preview", action="store_true", help="Serve interface only; no host polling")
    parser.add_argument("--models-root", type=pathlib.Path, help="Opt in to bounded GGUF metadata reads below this directory")
    parser.add_argument("--storage-path", type=pathlib.Path, default=pathlib.Path.home(), help="Existing path on the volume to display (default: home volume)")
    parser.add_argument("--legacy-routers", action="store_true", help="Enable optional Unified, Basalt and Loyal local health probes")
    args = parser.parse_args()
    MODELS_ROOT = args.models_root.resolve() if args.models_root else None
    STORAGE_PATH = args.storage_path.resolve()
    LEGACY_ROUTERS = args.legacy_routers
    if args.self_test:
        return 0 if unittest.TextTestRunner(verbosity=2).run(
            unittest.defaultTestLoader.loadTestsFromTestCase(Tests)).wasSuccessful() else 1
    if os.name != "nt" and not args.preview:
        parser.error("Live mode requires Windows")
    if not 1024 <= args.port <= 65535:
        parser.error("Port must be 1024–65535")
    try:
        server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    except OSError:
        print("Port could not be bound. No services were stopped or modified. Choose another with --port.")
        return 1
    if not args.preview:
        for target in (gpu_collector, host_collector, runtime_collector, direct_llama_collector, cooling_collector):
            threading.Thread(target=target, daemon=True).start()
    url = f"http://127.0.0.1:{args.port}/"
    print("LLM Hardware Visualizer:", url, "\nRead-only local observer. Ctrl+C to stop.")
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        STOP.set()
        child = CHILD
        if child is not None and child.poll() is None:
            child.terminate()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
