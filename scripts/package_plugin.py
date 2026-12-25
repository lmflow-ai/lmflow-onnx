#!/usr/bin/env python3
"""Package a relocatable LMFlow Plugin ABI v3 release archive and verify it.

Produces:
  <out-dir>/<archive-stem>.tar.gz  (Unix targets)
  <out-dir>/<archive-stem>.zip     (Windows targets)

Archive internal layout (shared_plugin, Unix):
  <archive-stem>/
    <liblmflow_*.so | liblmflow_*.dylib>
    deps/                # private non-system runtime shared libs (when present)
    plugin.json          # self-describing bundle metadata
    LICENSE
    README.md

Archive internal layout (shared_plugin, Windows):
  <archive-stem>/
    <lmflow_*.dll>
    <*.dll>              # private runtime DLLs alongside entrypoint (LoadLibraryExW DLL_LOAD_DIR)
    deps/                # optional third-party license/notice docs
    plugin.json
    LICENSE
    README.md

Archive internal layout (static_lib, e.g. android-arm64):
  <archive-stem>/
    lib/lib*.a
    include/...          # public headers (when present)
    plugin.json
    LICENSE
    README.md
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from collections import deque
from pathlib import Path

LINUX_SYSTEM_PREFIXES = (
    "/lib/",
    "/lib64/",
    "/usr/lib/",
    "/usr/lib64/",
)
LINUX_SYSTEM_SONAMES = (
    "linux-vdso.so",
    "ld-linux",
    "libc.so",
    "libm.so",
    "libpthread.so",
    "libdl.so",
    "librt.so",
    "libstdc++.so",
    "libgcc_s.so",
    "libgomp.so",
    "libvulkan.so",
    "libGL",
    "libX",
)
MACOS_SYSTEM_PREFIXES = (
    "/usr/lib/",
    "/System/Library/",
)


def run(cmd: list[str], env: dict[str, str] | None = None, check: bool = True) -> str:
    proc = subprocess.run(cmd, env=env, text=True, capture_output=True)
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return proc.stdout


def is_linux_system_lib(soname: str, resolved: str) -> bool:
    if any(soname.startswith(p) for p in LINUX_SYSTEM_SONAMES):
        return True
    if any(resolved.startswith(p) for p in LINUX_SYSTEM_PREFIXES):
        return True
    return False


def parse_ldd(elf_path: Path, search_dirs: list[Path]) -> list[tuple[str, str]]:
    env = dict(os.environ)
    if search_dirs:
        existing = env.get("LD_LIBRARY_PATH", "")
        joined = ":".join(str(d) for d in search_dirs if d.is_dir())
        env["LD_LIBRARY_PATH"] = f"{joined}:{existing}" if existing else joined
    out = run(["ldd", str(elf_path)], env=env)
    deps: list[tuple[str, str]] = []
    for line in out.splitlines():
        line = line.strip()
        if "=>" not in line:
            continue
        left, right = line.split("=>", 1)
        soname = left.strip()
        right = right.strip()
        if right.startswith("not found"):
            raise RuntimeError(f"unresolved shared library {soname} in {elf_path}")
        resolved = right.split("(", 1)[0].strip()
        if resolved:
            deps.append((soname, resolved))
    return deps


def bundle_linux(plugin_dst: Path, deps_dir: Path, search_dirs: list[Path]) -> list[str]:
    copied: dict[str, Path] = {}
    queue: deque[tuple[Path, list[Path]]] = deque([(plugin_dst, list(search_dirs))])

    while queue:
        cur_elf, cur_dirs = queue.popleft()
        for soname, resolved in parse_ldd(cur_elf, cur_dirs):
            if is_linux_system_lib(soname, resolved):
                continue
            if soname in copied:
                continue
            src_real = Path(resolved).resolve()
            if not src_real.is_file():
                raise RuntimeError(f"resolved dependency does not exist: {src_real}")
            deps_dir.mkdir(parents=True, exist_ok=True)
            dst = deps_dir / soname
            shutil.copy2(src_real, dst)
            os.chmod(dst, 0o755)
            copied[soname] = dst
            next_dirs = list(cur_dirs)
            if src_real.parent not in next_dirs:
                next_dirs.insert(0, src_real.parent)
            queue.append((dst, next_dirs))

    if copied:
        run(["patchelf", "--set-rpath", "$ORIGIN/deps:$ORIGIN", str(plugin_dst)])
        for dep_path in copied.values():
            run(["patchelf", "--set-rpath", "$ORIGIN", str(dep_path)])
    else:
        run(["patchelf", "--remove-rpath", str(plugin_dst)], check=False)

    # Audit: verify ldd on plugin_dst resolves everything from system or bundle deps/
    clean_env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
    audit_out = run(["ldd", str(plugin_dst)], env=clean_env)
    deps_resolved = str(deps_dir.resolve()) if deps_dir.exists() else ""
    for line in audit_out.splitlines():
        line = line.strip()
        if "=>" not in line:
            continue
        left, right = line.split("=>", 1)
        soname = left.strip()
        right = right.strip()
        if right.startswith("not found"):
            raise RuntimeError(f"audit failed: {soname} not found in {plugin_dst}\n{audit_out}")
        resolved = right.split("(", 1)[0].strip()
        if is_linux_system_lib(soname, resolved):
            continue
        if deps_resolved and str(Path(resolved).resolve()).startswith(deps_resolved + "/"):
            continue
        raise RuntimeError(
            f"audit failed: {plugin_dst} still links non-bundled {soname} => {resolved}"
        )
    return sorted(copied.keys())


def macho_rpaths(macho: Path) -> list[str]:
    out = run(["otool", "-l", str(macho)])
    rpaths: list[str] = []
    lines = out.splitlines()
    for i, line in enumerate(lines):
        if "cmd LC_RPATH" in line:
            for j in range(i + 1, min(i + 6, len(lines))):
                m = re.match(r"\s*path\s+(.+?)\s+\(offset", lines[j])
                if m:
                    rpaths.append(m.group(1))
                    break
    return rpaths


def macho_deps(macho: Path) -> list[str]:
    out = run(["otool", "-L", str(macho)])
    own_id = run(["otool", "-D", str(macho)]).splitlines()
    self_id = own_id[1].strip() if len(own_id) > 1 else ""
    deps: list[str] = []
    for line in out.splitlines()[1:]:
        line = line.strip()
        if not line:
            continue
        ref = line.split(" (", 1)[0].strip()
        if not ref or ref == self_id:
            continue
        deps.append(ref)
    return deps


def resolve_macos_ref(ref: str, origin_dir: Path, rpaths: list[str], search_dirs: list[Path]) -> Path:
    if ref.startswith("/"):
        p = Path(ref)
        if p.exists():
            return p.resolve()
        raise RuntimeError(f"macOS dependency not found on disk: {ref}")

    if ref.startswith("@loader_path/"):
        rel = ref[len("@loader_path/"):]
        p = origin_dir / rel
        if p.exists():
            return p.resolve()

    if ref.startswith("@rpath/"):
        rel = ref[len("@rpath/"):]
        candidates: list[Path] = []
        for rp in rpaths:
            if rp.startswith("@loader_path"):
                rp_dir = origin_dir / rp[len("@loader_path"):].lstrip("/")
            elif rp.startswith("@executable_path"):
                continue
            else:
                rp_dir = Path(rp)
            candidates.append(rp_dir / rel)
        for d in search_dirs:
            candidates.append(d / rel)
        candidates.append(origin_dir / rel)
        for c in candidates:
            if c.exists():
                return c.resolve()

    raise RuntimeError(f"cannot resolve macOS dependency {ref} (origin={origin_dir}, search_dirs={search_dirs})")


def bundle_macos(plugin_src: Path, plugin_dst: Path, deps_dir: Path, search_dirs: list[Path]) -> list[str]:
    copied: dict[str, Path] = {}
    origin_map: dict[Path, Path] = {plugin_dst: plugin_src.resolve().parent}
    rpath_map: dict[Path, list[str]] = {plugin_dst: macho_rpaths(plugin_dst)}
    refs_to_rewrite: dict[Path, list[tuple[str, str]]] = {}

    queue: deque[Path] = deque([plugin_dst])
    while queue:
        cur = queue.popleft()
        cur_origin = origin_map[cur]
        cur_rpaths = rpath_map[cur]
        rewrites: list[tuple[str, str]] = []
        for ref in macho_deps(cur):
            if any(ref.startswith(p) for p in MACOS_SYSTEM_PREFIXES):
                continue
            resolved = resolve_macos_ref(ref, cur_origin, cur_rpaths, search_dirs)
            dep_basename = Path(ref).name
            if dep_basename not in copied:
                deps_dir.mkdir(parents=True, exist_ok=True)
                dst = deps_dir / dep_basename
                shutil.copy2(resolved, dst)
                os.chmod(dst, 0o755)
                copied[dep_basename] = dst
                origin_map[dst] = resolved.parent
                rpath_map[dst] = macho_rpaths(dst)
                queue.append(dst)
            new_ref = f"@loader_path/deps/{dep_basename}" if cur == plugin_dst else f"@loader_path/{dep_basename}"
            rewrites.append((ref, new_ref))
        refs_to_rewrite[cur] = rewrites

    os.chmod(plugin_dst, 0o755)
    for macho, rewrites in refs_to_rewrite.items():
        run(["install_name_tool", "-id", f"@rpath/{macho.name}", str(macho)])
        for old_ref, new_ref in rewrites:
            run(["install_name_tool", "-change", old_ref, new_ref, str(macho)])
        for rp in macho_rpaths(macho):
            if rp.startswith("/"):
                run(["install_name_tool", "-delete_rpath", rp, str(macho)], check=False)

    all_machos = [plugin_dst, *copied.values()]
    for macho in all_machos:
        run(["codesign", "--force", "--sign", "-", str(macho)])

    # Audit every Mach-O
    for macho in all_machos:
        for ref in macho_deps(macho):
            if any(ref.startswith(p) for p in MACOS_SYSTEM_PREFIXES):
                continue
            if ref.startswith("@loader_path/"):
                continue
            raise RuntimeError(f"macOS audit failed: {macho.name} still references non-relocatable {ref}")

    return sorted(copied.keys())


def bundle_windows(plugin_dst: Path, bundle_dir: Path, search_dirs: list[Path]) -> list[str]:
    """Copy non-system runtime DLLs from --search-dir into bundle_dir next to <plugin>.dll.

    LMFlow loads Windows plugins with LoadLibraryExW(LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
    LOAD_LIBRARY_SEARCH_DEFAULT_DIRS), so private dependency DLLs must live next to the
    plugin DLL at bundle root rather than under deps/.
    """
    copied: dict[str, Path] = {}
    plugin_lower = plugin_dst.name.lower()
    for d in search_dirs:
        if not d.is_dir():
            continue
        for item in sorted(d.iterdir()):
            if not item.is_file():
                continue
            name_lower = item.name.lower()
            if not name_lower.endswith(".dll") or name_lower == plugin_lower:
                continue
            if item.name in copied:
                continue
            dst = bundle_dir / item.name
            shutil.copy2(item.resolve(), dst)
            copied[item.name] = dst
    return sorted(copied.keys())


def verify_shared_archive(archive: Path, cli_path: Path, expected_kernels: list[str]) -> None:
    with tempfile.TemporaryDirectory(prefix="lmflow-verify-") as tmp:
        tmp_path = Path(tmp)
        unpack_dir = tmp_path / "unpacked"
        unpack_dir.mkdir()
        if archive.suffix.lower() == ".zip":
            with zipfile.ZipFile(archive, "r") as zf:
                zf.extractall(unpack_dir)
        else:
            with tarfile.open(archive, "r:gz") as tf:
                tf.extractall(unpack_dir)
        roots = [p for p in unpack_dir.iterdir() if p.is_dir()]
        if len(roots) != 1:
            raise RuntimeError(f"expected single top-level directory in archive, got {roots}")
        bundle_root = roots[0]
        meta_path = bundle_root / "plugin.json"
        if not meta_path.is_file():
            raise RuntimeError(f"missing plugin.json in {bundle_root}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        entrypoint = bundle_root / meta["entrypoint"]
        if not entrypoint.is_file():
            raise RuntimeError(f"missing entrypoint {entrypoint}")

        # Clean environment: strip LD_LIBRARY_PATH / DYLD_LIBRARY_PATH to prove relocatability.
        base_env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "DYLD_FALLBACK_LIBRARY_PATH", "LMFLOW_KERNEL_PATH", "LMFLOW_PLUGIN_HOME")
        }
        env = dict(base_env)
        env["LMFLOW_KERNEL_PATH"] = str(bundle_root)
        out = run([str(cli_path), "kernels", "--json", "--contracts"], env=env)
        data = json.loads(out)
        by_name = {k["name"]: k for k in data.get("kernels", [])}
        for name in expected_kernels:
            if name not in by_name:
                raise RuntimeError(
                    f"expected kernel {name!r} not found when loading unpacked archive {archive.name}; "
                    f"found: {sorted(by_name)}"
                )
            status = by_name[name].get("contract", {}).get("status")
            if status not in ("declared", "dynamic"):
                raise RuntimeError(
                    f"kernel {name!r} contract status is {status!r}, expected 'declared' or 'dynamic'"
                )

        # End-to-end plugin store verification: install + verify into isolated LMFLOW_PLUGIN_HOME.
        store_env = dict(base_env)
        store_env["LMFLOW_PLUGIN_HOME"] = str(tmp_path / "plugin-home")
        run([str(cli_path), "plugin", "install", str(archive.resolve())], env=store_env)
        run([str(cli_path), "plugin", "verify", meta["name"]], env=store_env)
        print(f"Verified relocatable archive {archive.name}: kernels={expected_kernels} + plugin install/verify OK")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-archive", type=Path, help="Only verify an existing packaged .tar.gz/.zip archive")
    ap.add_argument("--kind", choices=["shared_plugin", "static_lib"])
    ap.add_argument("--name", help="Package name, e.g. lmflow-onnx")
    ap.add_argument("--repo", help="GitHub repo, e.g. lmflow-ai/lmflow-onnx")
    ap.add_argument("--tag", help="Release tag, e.g. v0.6.0")
    ap.add_argument("--target", help="Target triple/slug, e.g. linux-x86_64 or windows-x86_64")
    ap.add_argument("--plugin-binary", type=Path, help="Built plugin .so/.dylib/.dll (for shared_plugin)")
    ap.add_argument("--static-lib", type=Path, action="append", default=[], help="Static .a archives (for static_lib)")
    ap.add_argument("--include-dir", type=Path, help="Optional public include directory (for static_lib)")
    ap.add_argument("--search-dir", type=Path, action="append", default=[], help="Extra dep library search dir")
    ap.add_argument("--extra-dep-doc", type=Path, action="append", default=[], help="Third-party notices to copy into deps/")
    ap.add_argument("--kernels", required=True, help="Comma-separated kernel names")
    ap.add_argument("--repo-root", type=Path, default=Path("."), help="Repo root containing LICENSE/README.md")
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--verify-cli", type=Path, help="Path to lmflow CLI for clean relocatability verification")
    args = ap.parse_args()

    kernels = [k.strip() for k in args.kernels.split(",") if k.strip()]
    if args.verify_archive:
        if not args.verify_cli:
            raise RuntimeError("--verify-cli is required with --verify-archive")
        verify_shared_archive(args.verify_archive, args.verify_cli, kernels)
        return 0
    for req in ("kind", "name", "repo", "tag", "target", "out_dir"):
        if not getattr(args, req):
            raise RuntimeError(f"--{req.replace('_', '-')} is required when packaging")
    version = args.tag.lstrip("v")
    stem = f"{args.name}-{args.tag}-{args.target}"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    is_windows_target = args.target.startswith("windows-")
    archive_path = args.out_dir / (f"{stem}.zip" if is_windows_target else f"{stem}.tar.gz")

    with tempfile.TemporaryDirectory(prefix="lmflow-stage-") as stage_tmp:
        stage_root = Path(stage_tmp)
        bundle_dir = stage_root / stem
        bundle_dir.mkdir(parents=True)

        bundled_deps: list[str] = []
        entrypoint = ""

        if args.kind == "shared_plugin":
            if not args.plugin_binary or not args.plugin_binary.is_file():
                raise RuntimeError(f"missing --plugin-binary: {args.plugin_binary}")
            plugin_dst = bundle_dir / args.plugin_binary.name
            shutil.copy2(args.plugin_binary.resolve(), plugin_dst)
            os.chmod(plugin_dst, 0o755)
            entrypoint = plugin_dst.name
            deps_dir = bundle_dir / "deps"

            if args.target.startswith("linux-"):
                bundled_deps = bundle_linux(plugin_dst, deps_dir, args.search_dir)
            elif args.target.startswith("macos-"):
                bundled_deps = bundle_macos(args.plugin_binary, plugin_dst, deps_dir, args.search_dir)
            elif is_windows_target:
                bundled_deps = bundle_windows(plugin_dst, bundle_dir, args.search_dir)
            else:
                raise RuntimeError(f"unsupported shared_plugin target: {args.target}")

            existing_docs = [doc for doc in args.extra_dep_doc if doc.is_file()]
            if existing_docs:
                deps_dir.mkdir(parents=True, exist_ok=True)
                for doc in existing_docs:
                    shutil.copy2(doc, deps_dir / doc.name)
        else:
            lib_dir = bundle_dir / "lib"
            lib_dir.mkdir(parents=True)
            if not args.static_lib:
                raise RuntimeError("--static-lib is required for kind=static_lib")
            for lib in args.static_lib:
                if not lib.is_file():
                    raise RuntimeError(f"missing static lib: {lib}")
                shutil.copy2(lib.resolve(), lib_dir / lib.name)
            entrypoint = f"lib/{args.static_lib[0].name}"
            if args.include_dir and args.include_dir.is_dir():
                shutil.copytree(args.include_dir, bundle_dir / "include")

        for fname in ("LICENSE", "README.md"):
            src_file = args.repo_root / fname
            if src_file.is_file():
                shutil.copy2(src_file, bundle_dir / fname)

        meta = {
            "schema_version": 1,
            "name": args.name,
            "version": version,
            "tag": args.tag,
            "repo": args.repo,
            "target": args.target,
            "kind": args.kind,
            "entrypoint": entrypoint,
            "core_abi": 6,
            "plugin_abi": 3,
            "kernels": kernels,
            "bundled_deps": bundled_deps,
        }
        (bundle_dir / "plugin.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

        if is_windows_target:
            with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as zf:
                for p in sorted(bundle_dir.rglob("*")):
                    if p.is_file():
                        zf.write(p, p.relative_to(stage_root).as_posix())
        else:
            with tarfile.open(archive_path, "w:gz") as tf:
                tf.add(bundle_dir, arcname=stem)

    print(f"Packaged {archive_path} (bundled_deps={bundled_deps})")

    if args.kind == "shared_plugin" and args.verify_cli:
        verify_shared_archive(archive_path, args.verify_cli, kernels)

    return 0


if __name__ == "__main__":
    sys.exit(main())
