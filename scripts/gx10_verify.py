import os
import shutil
import torch


def check_cuda():
    if not torch.cuda.is_available():
        return {"cuda": False}
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(dev)
    return {
        "cuda": True,
        "name": props.name,
        "capability": f"{props.major}.{props.minor}",
        "total_mem_gb": props.total_memory / (1024**3),
    }


def main():
    report = {}
    report["torch"] = torch.__version__
    report["cuda_runtime_available"] = torch.cuda.is_available()
    report["cuda_info"] = check_cuda()
    report["bf16_supported"] = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    report["torch_compile_available"] = hasattr(torch, "compile")
    disk = shutil.disk_usage(".")
    report["disk_free_gb"] = disk.free / (1024**3)
    for k, v in report.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()



