import struct

from psm5mm import model as M


def test_loads_meshes_from_a_folder_with_spaces(tmp_path, monkeypatch):
    """Uses small made-up STL files, so it runs without the download."""
    root = tmp_path / "my meshes"
    v = [(0, 0, 0), (.01, 0, 0), (0, .01, 0), (0, 0, .01)]
    faces = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)] * 6
    stl = b"\0" * 80 + struct.pack("<I", len(faces)) + b"".join(
        struct.pack("<12fH", 0, 0, 0, *v[a], *v[b], *v[c], 0) for a, b, c in faces)
    for f in M.mesh_files():
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        (root / f).write_bytes(stl)
    monkeypatch.setattr(M, "MESH_ROOT", root)
    assert M.missing_meshes() == []
    model, _ = M.build()
    assert model.nmesh == len(M.mesh_files())


def test_lfs_pointer_counts_as_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "MESH_ROOT", tmp_path)
    f = tmp_path / M.mesh_files()[0]
    f.parent.mkdir(parents=True)
    f.write_text("version https://git-lfs.github.com/spec/v1\n")
    assert len(M.missing_meshes()) == len(M.mesh_files())
