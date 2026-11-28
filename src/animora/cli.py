import argparse, json
from . import hardware, planner

def main(argv=None):
    p = argparse.ArgumentParser("animora")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("hardware", help="detect hardware and print adaptive plan")
    a = p.parse_args(argv)
    if a.cmd == "hardware":
        rep = hardware.detect()
        out = rep.to_dict()
        out["plan"] = {k: (v.__dict__ if v else None) for k, v in planner.plan_placement(rep, ["llm", "image", "video", "tts", "stt"])["assignments"].items()}
        out["cpu_benchmark"] = planner.cpu_benchmark()
        print(json.dumps(out, indent=2))
