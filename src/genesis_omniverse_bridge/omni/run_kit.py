from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def append_library_path(env: dict[str, str], kit_root: Path) -> None:
    paths = [str(kit_root), str(kit_root / "plugins"), str(kit_root / "kernel/plugins")]
    if env.get("LD_LIBRARY_PATH"):
        paths.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = ":".join(paths)


def build_command(args: argparse.Namespace, kit_root: Path) -> list[str]:
    return [
        str(kit_root / "kit"),
        str(kit_root / args.app),
        "--no-window",
        "--portable-root",
        str(Path(args.portable_root).expanduser().resolve()),
        "--enable",
        "omni.usd",
        "--enable",
        "omni.usd.schema.usd_particle_field",
        "--enable",
        "omni.hydra.rtx",
        "--enable",
        "omni.kit.renderer.capture",
        "--/renderer/enabled=rtx",
        "--/renderer/active=rtx",
        "--/rtx/enabled=true",
        "--/persistent/rtx/modes/pt/enabled=true",
        "--/renderer/multiGpu/enabled=false",
        "--/renderer/multiGpu/autoEnable=false",
        f"--/UJITSO/datastore/localDataStore/largeChunkDiskBudgetMB={int(args.cache_budget_mb)}",
        "--exec",
        str(Path(args.exec_script).resolve()),
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch an Omniverse Kit RTX render for an exported Genesis demo.")
    parser.add_argument("--demo-dir", required=True, help="Directory containing manifest.json.")
    parser.add_argument("--stage-path", help="USD stage output path.")
    parser.add_argument("--kit-root", default=os.environ.get("OMNI_KIT_ROOT"), help="Path to a Kit runtime directory.")
    parser.add_argument("--app", default="apps/omni.app.viewport.kit")
    parser.add_argument("--portable-root", default="~/.cache/genesis-omniverse-bridge/kit-portable")
    parser.add_argument("--xdg-data-home", default="~/.cache/genesis-omniverse-bridge/xdg-data")
    parser.add_argument("--xdg-cache-home", default="~/.cache/genesis-omniverse-bridge/xdg-cache")
    parser.add_argument("--cuda-visible-devices", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    parser.add_argument("--cache-budget-mb", type=int, default=int(os.environ.get("OMNI_UJITSO_CACHE_BUDGET_MB", "204800")))
    parser.add_argument("--frame-list", help="Comma-separated frame list, for example 0,12,last.")
    parser.add_argument("--render-override", help="JSON object merged into manifest render_settings.")
    parser.add_argument("--exec-script", default=str(Path(__file__).with_name("render_demo.py")))
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.kit_root:
        raise SystemExit("Set OMNI_KIT_ROOT or pass --kit-root.")
    kit_root = Path(args.kit_root).expanduser().resolve()
    if not (kit_root / "kit").exists():
        raise FileNotFoundError(f"Kit executable not found: {kit_root / 'kit'}")
    if not (kit_root / args.app).exists():
        raise FileNotFoundError(f"Kit app not found: {kit_root / args.app}")

    env = os.environ.copy()
    env["OMNI_KIT_ACCEPT_EULA"] = env.get("OMNI_KIT_ACCEPT_EULA", "YES")
    env["XDG_DATA_HOME"] = str(Path(args.xdg_data_home).expanduser().resolve())
    env["XDG_CACHE_HOME"] = str(Path(args.xdg_cache_home).expanduser().resolve())
    env["CARB_APP_PATH"] = str(kit_root)
    env["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices
    env["OMNI_DEMO_DIR"] = str(Path(args.demo_dir).resolve())
    env["OMNI_DEMO_USD_PATH"] = str(Path(args.stage_path).resolve() if args.stage_path else Path(args.demo_dir).resolve() / "stage.usdc")
    if args.frame_list:
        env["OMNI_DEMO_FRAME_LIST"] = args.frame_list
    if args.render_override:
        env["OMNI_DEMO_RENDER_OVERRIDE"] = args.render_override
    env.pop("DISPLAY", None)
    append_library_path(env, kit_root)

    command = build_command(args, kit_root)
    print("[kit] " + " ".join(command), flush=True)
    if args.dry_run:
        return 0
    completed = subprocess.run(command, cwd=str(kit_root), env=env, check=False)
    return int(completed.returncode)


if __name__ == "__main__":
    sys.exit(main())
