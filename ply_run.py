from pathlib import Path

from ply import Ply

if __name__ == "__main__":
    test_names = ("triangle_sample", "point_sample")
    for name in test_names:
        ply_path_in = Path("data") / f"{name}.ply"
        ply_path_out = ply_path_in.with_stem(ply_path_in.stem + "_out")
        mesh = Ply(ply_path=str(ply_path_in))
        mesh.write(str(ply_path_out))
        assert ply_path_in.read_text() == ply_path_out.read_text()
