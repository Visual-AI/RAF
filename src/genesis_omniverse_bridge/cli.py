from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .donut_chocolate import run_simulation
from .cloth_statue import run_simulation as run_cloth_statue_simulation
from .video import encode_png_sequence


def simulate(args: argparse.Namespace) -> int:
    output_dir = run_simulation(args.config, backend_override=args.backend, output_dir_override=args.output_dir)
    print(output_dir)
    return 0


def render(args: argparse.Namespace) -> int:
    demo_dir = Path(args.demo_dir).resolve()
    manifest = json.loads((demo_dir / "manifest.json").read_text(encoding="utf-8"))
    kit_args = [
        sys.executable,
        "-m",
        "genesis_omniverse_bridge.omni.run_kit",
        "--demo-dir",
        str(demo_dir),
    ]
    if args.stage_path:
        kit_args.extend(["--stage-path", args.stage_path])
    if args.kit_root:
        kit_args.extend(["--kit-root", args.kit_root])
    if args.cuda_visible_devices:
        kit_args.extend(["--cuda-visible-devices", args.cuda_visible_devices])
    if args.portable_root:
        kit_args.extend(["--portable-root", args.portable_root])
    if args.xdg_data_home:
        kit_args.extend(["--xdg-data-home", args.xdg_data_home])
    if args.xdg_cache_home:
        kit_args.extend(["--xdg-cache-home", args.xdg_cache_home])
    if args.cache_budget_mb:
        kit_args.extend(["--cache-budget-mb", str(args.cache_budget_mb)])
    if args.frame_list:
        kit_args.extend(["--frame-list", args.frame_list])
    if args.render_override:
        kit_args.extend(["--render-override", args.render_override])
    subprocess.run(kit_args, check=True)

    frame_pattern = f"{manifest['demo_id']}_%04d.png"
    encode_png_sequence(demo_dir / "rtx_frames", demo_dir / "omniverse_render.mp4", fps=int(manifest["fps"]), pattern=frame_pattern)
    return 0


def run_example(args: argparse.Namespace) -> int:
    output_dir = run_simulation(args.config, backend_override=args.backend, output_dir_override=args.output_dir)
    frame_list = args.frame_list
    render_args = argparse.Namespace(
        demo_dir=str(output_dir),
        stage_path=None,
        kit_root=args.kit_root,
        cuda_visible_devices=args.cuda_visible_devices,
        portable_root=args.portable_root,
        xdg_data_home=args.xdg_data_home,
        xdg_cache_home=args.xdg_cache_home,
        cache_budget_mb=args.cache_budget_mb,
        frame_list=frame_list,
        render_override=args.render_override,
    )
    return render(render_args)


def simulate_cloth_statue(args: argparse.Namespace) -> int:
    output_dir = run_cloth_statue_simulation(args.config, backend_override=args.backend, output_dir_override=args.output_dir)
    print(output_dir)
    return 0


def run_cloth_statue(args: argparse.Namespace) -> int:
    output_dir = run_cloth_statue_simulation(args.config, backend_override=args.backend, output_dir_override=args.output_dir)
    render_args = argparse.Namespace(
        demo_dir=str(output_dir),
        stage_path=None,
        kit_root=args.kit_root,
        cuda_visible_devices=args.cuda_visible_devices,
        portable_root=args.portable_root,
        xdg_data_home=args.xdg_data_home,
        xdg_cache_home=args.xdg_cache_home,
        cache_budget_mb=args.cache_budget_mb,
        frame_list=args.frame_list,
        render_override=args.render_override,
    )
    return render(render_args)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Genesis simulation to Omniverse RTX rendering bridge.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    simulate_parser = subparsers.add_parser("simulate", help="Run Genesis simulation and export tracks.")
    simulate_parser.add_argument("--config", required=True)
    simulate_parser.add_argument("--backend", choices=("gpu", "cpu"))
    simulate_parser.add_argument("--output-dir")
    simulate_parser.set_defaults(func=simulate)

    render_parser = subparsers.add_parser("render", help="Render an exported demo with Omniverse Kit.")
    render_parser.add_argument("--demo-dir", required=True)
    render_parser.add_argument("--stage-path")
    render_parser.add_argument("--kit-root")
    render_parser.add_argument("--cuda-visible-devices")
    render_parser.add_argument("--portable-root")
    render_parser.add_argument("--xdg-data-home")
    render_parser.add_argument("--xdg-cache-home")
    render_parser.add_argument("--cache-budget-mb", type=int)
    render_parser.add_argument("--frame-list")
    render_parser.add_argument("--render-override")
    render_parser.set_defaults(func=render)

    cloth_parser = subparsers.add_parser("simulate-cloth-statue", help="Run the cloth/statue Genesis simulation and export tracks.")
    cloth_parser.add_argument("--config", default="configs/cloth_statue_3dgs.yaml")
    cloth_parser.add_argument("--backend", choices=("gpu", "cpu"))
    cloth_parser.add_argument("--output-dir")
    cloth_parser.set_defaults(func=simulate_cloth_statue)

    example_parser = subparsers.add_parser("run-example", help="Run the bundled donut/chocolate example end to end.")
    example_parser.add_argument("--config", default="configs/donut_chocolate.yaml")
    example_parser.add_argument("--backend", choices=("gpu", "cpu"))
    example_parser.add_argument("--output-dir")
    example_parser.add_argument("--kit-root")
    example_parser.add_argument("--cuda-visible-devices")
    example_parser.add_argument("--portable-root")
    example_parser.add_argument("--xdg-data-home")
    example_parser.add_argument("--xdg-cache-home")
    example_parser.add_argument("--cache-budget-mb", type=int)
    example_parser.add_argument("--frame-list")
    example_parser.add_argument("--render-override")
    example_parser.set_defaults(func=run_example)

    cloth_example_parser = subparsers.add_parser("run-cloth-statue", help="Run the cloth/statue example end to end.")
    cloth_example_parser.add_argument("--config", default="configs/cloth_statue_3dgs.yaml")
    cloth_example_parser.add_argument("--backend", choices=("gpu", "cpu"))
    cloth_example_parser.add_argument("--output-dir")
    cloth_example_parser.add_argument("--kit-root")
    cloth_example_parser.add_argument("--cuda-visible-devices")
    cloth_example_parser.add_argument("--portable-root")
    cloth_example_parser.add_argument("--xdg-data-home")
    cloth_example_parser.add_argument("--xdg-cache-home")
    cloth_example_parser.add_argument("--cache-budget-mb", type=int)
    cloth_example_parser.add_argument("--frame-list")
    cloth_example_parser.add_argument("--render-override")
    cloth_example_parser.set_defaults(func=run_cloth_statue)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
