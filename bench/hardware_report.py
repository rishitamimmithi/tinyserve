"""Write a hardware/software report so every result can be tied to the machine that made it."""
import json, platform, sys
import psutil, torch, transformers


def cpu_model() -> str:
    with open("/proc/cpuinfo") as f:
        for line in f:
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor()


def report() -> dict:
    return {
        "cpu": cpu_model(),
        "logical_cores": psutil.cpu_count(logical=True),
        "physical_cores": psutil.cpu_count(logical=False),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "gpu_available": torch.cuda.is_available(),
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "torch_threads_default": torch.get_num_threads(),
    }


if __name__ == "__main__":
    r = report()
    json.dump(r, open("results/hardware.json", "w"), indent=2)
    print(json.dumps(r, indent=2))
