"""Download the dVRK 3D meshes (about 1.5 MB) into third_party/dvrk_model.

Uses git with Git LFS, both included in Git for Windows. Safe to run again.
"""
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from psm5mm.model import MESH_ROOT, mesh_files, missing_meshes  # noqa: E402

URL = "https://github.com/jhu-dvrk/dvrk_model"
COMMIT = "85543781b1420c6e2618087c6cec9ac50ae75e49"


def git(*args):
    env = dict(os.environ, GIT_LFS_SKIP_SMUDGE="1")
    subprocess.run(["git", *args], check=True, env=env)


def main():
    if not missing_meshes():
        print("Meshes already present.")
        return 0
    try:
        if not (MESH_ROOT / ".git").exists():
            MESH_ROOT.mkdir(parents=True, exist_ok=True)
            git("init", "-q", str(MESH_ROOT))
            git("-C", str(MESH_ROOT), "remote", "add", "origin", URL)
        git("-C", str(MESH_ROOT), "fetch", "-q", "--depth", "1", "origin", COMMIT)
        git("-C", str(MESH_ROOT), "checkout", "-q", COMMIT)
        git("-C", str(MESH_ROOT), "lfs", "pull", "--include", ",".join(mesh_files()))
    except (OSError, subprocess.CalledProcessError) as e:
        print(f"Could not download the meshes: {e}")
        print("The simulator still runs, with simple shapes instead.")
        return 1
    left = missing_meshes()
    if left:
        print("Still missing:", *left, sep="\n  ")
        return 1
    print("Meshes ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
