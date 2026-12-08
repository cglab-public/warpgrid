#!/usr/bin/env python3
"""
WarpGrid Standalone Hardware & Platform Engineering Telemetry Collector.
Zero impact on WarpGrid's C++20 core binary; stdlib-only Python 3 (Linux / Windows / macOS).

Collects rich, privacy-safe hardware diagnostics so every community benchmark gives
WarpGrid engineers actionable data to optimize for that exact silicon:
- OS, kernel, virtualization/WSL, THP/HugePages, power plan / Large Pages
- Motherboard vendor/model, BIOS version/date
- CPU model, hybrid P/E/NUMA topology, caches, SIMD/ISA flags
- RAM total/available, DIMM speed/part numbers (Windows)
- GPUs: PCIe vendor/device IDs, Vulkan extensions (coopmat/subgroup/dma_buf),
  ROCm (rocminfo/rocm-smi), CUDA (nvidia-smi), Metal (allowlisted GPU fields only)
- NPUs: Intel AI Boost (ze_loader.dll / DirectML.dll / /dev/accel), AMD XDNA, Qualcomm Hexagon
- NVMe/Storage: drive models, firmware, bus

Privacy guarantee: never captures usernames, display/device serial numbers, GUIDs,
IP/MAC addresses, env vars, raw paths, or API keys.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def run_cmd(cmd: list[str], timeout: int = 12) -> str | None:
    exe = cmd[0]
    if not (Path(exe).is_file() or shutil.which(exe)):
        return None
    try:
        p = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        if p.returncode != 0:
            return None
        out = (p.stdout or "").strip()
        return out if out else None
    except Exception:
        return None


def read_text(path: str, limit: int = 4096) -> str | None:
    try:
        p = Path(path)
        if p.exists():
            return p.read_text(encoding="utf-8", errors="replace").strip()[:limit]
    except Exception:
        pass
    return None


def _sanitize_pnp_id(pnp: str | None) -> str | None:
    """Strip post-backslash instance/serial segments from Windows PNPDeviceID / InstanceId."""
    if not pnp:
        return pnp
    parts = pnp.split("\\")
    return "\\".join(parts[:2]) if len(parts) >= 2 else pnp


def collect_linux() -> dict[str, Any]:
    out: dict[str, Any] = {}

    dmi = {}
    for k, p in (
        ("board_vendor", "/sys/devices/virtual/dmi/id/board_vendor"),
        ("board_name", "/sys/devices/virtual/dmi/id/board_name"),
        ("board_version", "/sys/devices/virtual/dmi/id/board_version"),
        ("product_name", "/sys/devices/virtual/dmi/id/product_name"),
        ("sys_vendor", "/sys/devices/virtual/dmi/id/sys_vendor"),
        ("bios_vendor", "/sys/devices/virtual/dmi/id/bios_vendor"),
        ("bios_version", "/sys/devices/virtual/dmi/id/bios_version"),
        ("bios_date", "/sys/devices/virtual/dmi/id/bios_date"),
    ):
        v = read_text(p, 256)
        if v:
            dmi[k] = v
    out["motherboard_bios"] = dmi

    out["os_tuning"] = {
        "os_release": read_text("/etc/os-release", 1024),
        "is_wsl": "microsoft" in platform.release().lower(),
        "thp_enabled": read_text("/sys/kernel/mm/transparent_hugepage/enabled", 128),
        "nr_hugepages": read_text("/proc/sys/vm/nr_hugepages", 64),
        "vm_max_map_count": read_text("/proc/sys/vm/max_map_count", 64),
        "io_uring_disabled": read_text("/proc/sys/kernel/io_uring_disabled", 32),
    }

    cpu: dict[str, Any] = {"logical_cpus": os.cpu_count()}
    lscpu = run_cmd(["lscpu"])
    if lscpu:
        for field in (
            "Model name", "Architecture", "CPU(s)", "Thread(s) per core",
            "Core(s) per socket", "NUMA node(s)", "L1d cache", "L2 cache", "L3 cache",
        ):
            m = re.search(rf"^{re.escape(field)}:\s+(.+)$", lscpu, re.M)
            if m:
                cpu[field.lower().replace(" ", "_").replace("(", "").replace(")", "")] = m.group(1).strip()
        m_flags = re.search(r"^Flags:\s+(.+)$", lscpu, re.M)
        if m_flags:
            flags = set(m_flags.group(1).split())
            isa_of_interest = [
                "avx2", "fma", "f16c", "avx_vnni", "avx512f", "avx512_vnni",
                "avx512_bf16", "amx_bf16", "amx_int8", "asimddp", "i8mm",
                "bf16", "sve", "sve2", "sme", "sme2",
            ]
            cpu["key_isa_flags"] = sorted(flags.intersection(isa_of_interest))
    caps = sorted({
        read_text(str(p), 32)
        for p in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpu_capacity")
        if read_text(str(p), 32)
    })
    if caps:
        cpu["cpu_capacity_tiers"] = caps
    out["cpu"] = cpu

    mem: dict[str, Any] = {}
    meminfo = read_text("/proc/meminfo", 4096)
    if meminfo:
        for k in ("MemTotal", "MemAvailable", "SwapTotal", "HugePages_Total", "Hugepagesize"):
            m = re.search(rf"^{k}:\s+(\d+)\s*(kB)?", meminfo, re.M)
            if m:
                mem[k.lower()] = int(m.group(1))
    out["memory"] = mem

    gpus: dict[str, Any] = {}
    if lspci := run_cmd(["lspci", "-nn"]):
        gpus["pci_display_and_accel"] = [
            line for line in lspci.splitlines()
            if re.search(r"VGA|3D controller|Display controller|Processing accelerators|NPU", line, re.I)
        ]
    if nv := run_cmd([
        "nvidia-smi",
        "--query-gpu=name,driver_version,memory.total,pcie.link.gen.current,pcie.link.width.current",
        "--format=csv,noheader",
    ]):
        gpus["nvidia_smi"] = nv.splitlines()
    if rocm := run_cmd(["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--showclocks"]):
        # Strip any GUID / Serial lines for privacy
        filtered = [
            ln for ln in rocm.splitlines()
            if not re.search(r"\b(GUID|Serial|Unique ID)\b", ln, re.I)
        ]
        gpus["rocm_smi"] = "\n".join(filtered)[:2000]
    if rocminfo := run_cmd(["rocminfo"]):
        gpus["rocminfo_summary"] = [
            line.strip() for line in rocminfo.splitlines()
            if re.search(r"Name:\s+gfx|Marketing Name:|Wavefront Size:|Compute Unit:|Local Memory", line)
        ][:30]
    out["gpus"] = gpus

    accel_nodes = sorted(p.name for p in Path("/dev/accel").glob("*")) if Path("/dev/accel").exists() else []
    dri_nodes = sorted(p.name for p in Path("/dev/dri").glob("*")) if Path("/dev/dri").exists() else []
    out["npu_and_dev_nodes"] = {"dev_accel_names": accel_nodes, "dev_dri_names": dri_nodes}

    if lsblk := run_cmd(["lsblk", "-d", "-o", "NAME,MODEL,SIZE,ROTA,TRAN"]):
        out["storage"] = lsblk.splitlines()

    return out


def collect_windows() -> dict[str, Any]:
    ps_script = r"""
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$res = @{}
$cs = Get-CimInstance Win32_ComputerSystem
$bb = Get-CimInstance Win32_BaseBoard
$bios = Get-CimInstance Win32_BIOS
$os = Get-CimInstance Win32_OperatingSystem
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
$dimms = @(Get-CimInstance Win32_PhysicalMemory | Select-Object Manufacturer,PartNumber,Capacity,Speed,ConfiguredClockSpeed)
$gpus = @(Get-CimInstance Win32_VideoController | Select-Object Name,PNPDeviceID,DriverVersion,AdapterRAM,Status)
$npus = @(Get-PnpDevice -Class ComputeAccelerator -ErrorAction SilentlyContinue | Select-Object FriendlyName,InstanceId,Status)
$disks = @(Get-PhysicalDisk -ErrorAction SilentlyContinue | Select-Object FriendlyName,MediaType,BusType,Size,FirmwareVersion)
$power_raw = (& powercfg /getactivescheme 2>&1) -join " "
$power = if ($power_raw -match "e9a42b02-d5df-448d-aa00-03f14749eb61|Ultimate Performance") { "ultimate_performance" }
         elseif ($power_raw -match "8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c|High performance") { "high_performance" }
         elseif ($power_raw -match "381b4222-f694-41f0-9685-ff5bb260df2e|Balanced") { "balanced" }
         elseif ($power_raw -match "a1841308-3541-4fab-bc81-f71556f20b4a|Power saver") { "power_saver" }
         else { "custom_or_oem" }
$priv = (& whoami /priv 2>&1) -join "`n"
$dlls = @{}
foreach ($d in @("vulkan-1.dll","ze_loader.dll","ze_intel_npu.dll","DirectML.dll","QnnHtp.dll")) {
    $fp = Join-Path "$env:WINDIR\System32" $d
    $dlls[$d] = if (Test-Path $fp) { (Get-Item $fp).VersionInfo.FileVersion } else { $null }
}
$res["motherboard_bios"] = @{
    system_manufacturer = $cs.Manufacturer
    system_model = $cs.Model
    board_vendor = $bb.Manufacturer
    board_name = $bb.Product
    bios_vendor = $bios.Manufacturer
    bios_version = $bios.SMBIOSBIOSVersion
    bios_date = "$($bios.ReleaseDate)"
}
$res["os_tuning"] = @{
    caption = $os.Caption
    version = $os.Version
    build = $os.BuildNumber
    power_scheme = $power
    large_pages_privilege = ($priv -match "SeLockMemoryPrivilege")
}
$res["cpu"] = @{
    name = $cpu.Name
    physical_cores = $cpu.NumberOfCores
    logical_processors = $cpu.NumberOfLogicalProcessors
    max_clock_mhz = $cpu.MaxClockSpeed
    l2_kb = $cpu.L2CacheSize
    l3_kb = $cpu.L3CacheSize
}
$res["memory"] = @{
    total_kb = $os.TotalVisibleMemorySize
    free_kb = $os.FreePhysicalMemory
    dimms = $dimms
}
$res["gpus"] = $gpus
$res["npu_and_dlls"] = @{ devices = $npus; system32_dlls = $dlls }
$res["storage"] = $disks
$res | ConvertTo-Json -Depth 6
"""
    raw = run_cmd(["powershell", "-NoProfile", "-Command", ps_script], timeout=25)
    if not raw:
        return {"error": "powershell_telemetry_unavailable"}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return {"error": "powershell_json_parse_failed"}

    # Privacy scrub: strip device instance/serial tails from PNPDeviceID & InstanceId
    for g in data.get("gpus") or []:
        if isinstance(g, dict) and "PNPDeviceID" in g:
            g["PNPDeviceID"] = _sanitize_pnp_id(g.get("PNPDeviceID"))
    npu_block = data.get("npu_and_dlls") or {}
    for n in npu_block.get("devices") or []:
        if isinstance(n, dict) and "InstanceId" in n:
            n["InstanceId"] = _sanitize_pnp_id(n.get("InstanceId"))
    return data


def collect_macos() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, key in (
        ("model", "hw.model"),
        ("cpu_brand", "machdep.cpu.brand_string"),
        ("physical_cores", "hw.physicalcpu"),
        ("logical_cores", "hw.logicalcpu"),
        ("perf_cores", "hw.perflevel0.physicalcpu"),
        ("eff_cores", "hw.perflevel1.physicalcpu"),
        ("mem_bytes", "hw.memsize"),
    ):
        v = run_cmd(["sysctl", "-n", key])
        if v:
            out[k] = v
    if sp := run_cmd(["system_profiler", "SPDisplaysDataType", "-json"], timeout=15):
        try:
            parsed = json.loads(sp)
            # Explicit GPU-only allowlist (strips spdisplays_ndrvs monitor serial numbers)
            allow = (
                "sppci_model", "sppci_cores", "sppci_vendor", "sppci_bus",
                "spdisplays_vram", "spdisplays_vram_shared", "spdisplays_metal",
                "spdisplays_mtlgpucopy",
            )
            gpus_clean = []
            for item in parsed.get("SPDisplaysDataType") or []:
                if isinstance(item, dict):
                    gpus_clean.append({k: item[k] for k in allow if k in item})
            out["displays_gpu"] = gpus_clean
        except json.JSONDecodeError:
            pass
    return out


def collect_vulkan_common() -> dict[str, Any]:
    vk: dict[str, Any] = {}
    if summary := run_cmd(["vulkaninfo", "--summary"], timeout=15):
        vk["summary_lines"] = [
            line.strip() for line in summary.splitlines()
            if re.search(
                r"Vulkan Instance Version|deviceName|driverName|driverInfo|vendorID|deviceID|deviceType|apiVersion",
                line,
            )
        ][:40]
    if full := run_cmd(["vulkaninfo"], timeout=20):
        vk["key_extensions"] = sorted({
            m.group(0) for m in re.finditer(
                r"VK_(?:KHR_cooperative_matrix|EXT_subgroup_size_control|EXT_external_memory_host|EXT_external_memory_dma_buf|EXT_memory_budget|KHR_16bit_storage|KHR_shader_float16_int8)",
                full,
            )
        })
        vk["coopmat_props"] = [
            line.strip() for line in full.splitlines()
            if re.search(r"shaderBFloat16CooperativeMatrix|shaderFloat8CooperativeMatrix|cooperativeMatrix\b", line)
        ][:20]
    return vk


def main() -> int:
    ap = argparse.ArgumentParser(description="Collect privacy-safe hardware & platform telemetry for WarpGrid benchmarks")
    ap.add_argument("-o", "--out", default="hardware_telemetry.json", help="Output JSON path")
    ap.add_argument("--warpgrid-bin", default="", help="Optional path to warpgrid binary to capture --version")
    args = ap.parse_args()

    sys_name = platform.system()
    payload: dict[str, Any] = {
        "schema_version": "warpgrid-hw-telemetry-v1",
        "timestamp_iso": dt.datetime.now().astimezone().isoformat(),
        "platform": {
            "system": sys_name,
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "vulkan": collect_vulkan_common(),
    }
    if args.warpgrid_bin:
        bin_path = Path(args.warpgrid_bin)
        if bin_path.is_file():
            payload["warpgrid_version"] = run_cmd([str(bin_path.resolve()), "--version"])

    if sys_name == "Linux":
        payload["host"] = collect_linux()
    elif sys_name == "Windows":
        payload["host"] = collect_windows()
    elif sys_name == "Darwin":
        payload["host"] = collect_macos()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Final recursive privacy scrub: strip any stray GUIDs (xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx)
    guid_re = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
    def scrub_rec(v: Any) -> Any:
        if isinstance(v, str):
            return guid_re.sub("<redacted-guid>", v)
        if isinstance(v, list):
            return [scrub_rec(x) for x in v]
        if isinstance(v, dict):
            return {k: scrub_rec(val) for k, val in v.items()}
        return v
    payload = scrub_rec(payload)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[warpgrid-telemetry] Wrote privacy-safe hardware snapshot ({out_path.name})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
