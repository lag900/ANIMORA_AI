"""Hardware detection (spec 501+): NVIDIA GPU, VRAM, driver, CUDA, RAM, disk, toolchain."""
from __future__ import annotations
import shutil, subprocess, re
from dataclasses import dataclass, field, asdict
import psutil

@dataclass
class GPU:
    name: str
    vram_total_mb: int
    vram_free_mb: int
    driver: str
    compute_cap: str | None = None

@dataclass
class HardwareReport:
    cpu_cores: int
    ram_total_mb: int
    ram_available_mb: int
    disk_free_gb: float
    gpus: list[GPU] = field(default_factory=list)
    cuda_version: str | None = None
    nvenc: bool = False
    tools: dict[str, bool] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def has_gpu(self) -> bool:
        return bool(self.gpus)

    @property
    def total_vram_mb(self) -> int:
        return sum(g.vram_total_mb for g in self.gpus)

    def tier(self) -> str:
        """Capability tier from the largest single GPU. Thresholds are heuristics, not benchmarks."""
        if not self.gpus:
            return "cpu-only"
        v = max(g.vram_total_mb for g in self.gpus)
        if v >= 40000: return "workstation"
        if v >= 20000: return "high"
        if v >= 11000: return "mid"
        if v >= 5500: return "low"
        return "minimal"

    def to_dict(self) -> dict:
        d = asdict(self); d["tier"] = self.tier(); return d

def _run(cmd: list[str], timeout: int = 10) -> str | None:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout if r.returncode == 0 else None

def parse_nvidia_smi_csv(text: str) -> list[GPU]:
    """Parse `nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version,compute_cap --format=csv,noheader,nounits`."""
    gpus = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            gpus.append(GPU(parts[0], int(float(parts[1])), int(float(parts[2])), parts[3],
                            parts[4] if len(parts) > 4 else None))
        except ValueError:
            continue
    return gpus

def parse_cuda_version(smi_header: str) -> str | None:
    m = re.search(r"CUDA Version:\s*([\d.]+)", smi_header)
    return m.group(1) if m else None

def detect(runner=_run, disk_path: str = "/") -> HardwareReport:
    vm = psutil.virtual_memory()
    rep = HardwareReport(
        cpu_cores=psutil.cpu_count(logical=True) or 1,
        ram_total_mb=vm.total // 2**20, ram_available_mb=vm.available // 2**20,
        disk_free_gb=round(shutil.disk_usage(disk_path).free / 2**30, 1))
    q = runner(["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version,compute_cap",
                "--format=csv,noheader,nounits"])
    if q is None:
        rep.notes.append("nvidia-smi unavailable: no NVIDIA driver/GPU detected; GPU paths are disabled")
    else:
        rep.gpus = parse_nvidia_smi_csv(q)
        hdr = runner(["nvidia-smi"])
        rep.cuda_version = parse_cuda_version(hdr or "")
    enc = runner(["ffmpeg", "-hide_banner", "-encoders"])
    rep.nvenc = bool(enc and "h264_nvenc" in enc)
    for t in ("ffmpeg", "blender", "ollama", "llama-server", "llama-cli", "piper"):
        rep.tools[t] = shutil.which(t) is not None
    if rep.nvenc and not rep.gpus:
        rep.notes.append("ffmpeg lists nvenc encoders but no GPU found: encoders are not usable")
        rep.nvenc = False
    return rep
