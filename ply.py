import numpy as np
import os


class Ply(object):
    """Class to represent a ply in memory, read plys, and write plys.
    """

    def __init__(self, ply_path=None, triangles=None, points=None, normals=None, colors=None):
        """Initialize the in memory ply representation.

        Args:
            ply_path (str, optional): Path to .ply file to read (note only
                supports text mode, not binary mode). Defaults to None.
            triangles (numpy.array [k, 3], optional): each row is a list of point indices used to
                render triangles. Defaults to None.
            points (numpy.array [n, 3], optional): each row represents a 3D point. Defaults to None.
            normals (numpy.array [n, 3], optional): each row represents the normal vector for the
                corresponding 3D point. Defaults to None.
            colors (numpy.array [n, 3], optional): each row represents the color of the
                corresponding 3D point. Defaults to None.
        """
        super().__init__()

        # If ply_path is provided, load from file and ignore other inputs.
        # Otherwise, store the provided arrays directly.
        if ply_path is not None:
            self.triangles, self.points, self.normals, self.colors = self.read(ply_path)
        else:
            self.triangles = triangles
            self.points = points
            self.normals = normals
            self.colors = colors

        # Validate: number of normals must match number of points.
        if self.normals is not None and self.points is not None:
            if len(self.points) != len(self.normals):
                raise ValueError("Number of points and normals must be equal.")

        # Validate: number of colors must match number of points.
        if self.colors is not None and self.points is not None:
            if len(self.points) != len(self.colors):
                raise ValueError("Number of points and colors must be equal.")

    def write(self, ply_path):
        """Write mesh, point cloud, or oriented point cloud to ply file.

        Args:
            ply_path (str): Output ply path.
        """
        with open(ply_path, "w") as f:
            # --- Header ---
            f.write("ply\n")
            f.write("format ascii 1.0\n")

            # Vertex element: number of points
            n_points = len(self.points)
            f.write(f"element vertex {n_points}\n")
            f.write("property float x\n")
            f.write("property float y\n")
            f.write("property float z\n")

            # Optional normal properties
            if self.normals is not None:
                f.write("property float nx\n")
                f.write("property float ny\n")
                f.write("property float nz\n")

            # Optional color properties
            if self.colors is not None:
                f.write("property uchar red\n")
                f.write("property uchar green\n")
                f.write("property uchar blue\n")

            # Optional face element
            if self.triangles is not None:
                n_faces = len(self.triangles)
                f.write(f"element face {n_faces}\n")
                f.write("property list uchar int vertex_index\n")

            f.write("end_header\n")

            # --- Vertex data ---
            for i in range(n_points):
                # x y z
                line = f"{self.points[i, 0]} {self.points[i, 1]} {self.points[i, 2]}"

                # nx ny nz (if present)
                if self.normals is not None:
                    line += f" {self.normals[i, 0]} {self.normals[i, 1]} {self.normals[i, 2]}"

                # red green blue (if present) — stored as integers
                if self.colors is not None:
                    r = int(self.colors[i, 0])
                    g = int(self.colors[i, 1])
                    b = int(self.colors[i, 2])
                    line += f" {r} {g} {b}"

                f.write(line + "\n")

            # --- Face data ---
            if self.triangles is not None:
                for i in range(len(self.triangles)):
                    v0 = self.triangles[i, 0]
                    v1 = self.triangles[i, 1]
                    v2 = self.triangles[i, 2]
                    f.write(f"3 {v0} {v1} {v2}\n")

    def read(self, ply_path):
        """Read a ply into memory.

        Args:
            ply_path (str): Path to ply file to read.

        Returns:
            tuple: (triangles, points, normals, colors)
                triangles (numpy.array [k, 3] or None)
                points    (numpy.array [n, 3])
                normals   (numpy.array [n, 3] or None)
                colors    (numpy.array [n, 3] or None)
        """
        with open(ply_path, 'r') as f:
            lines = f.readlines()

        # ------------------------------------------------------------------ #
        # Parse header                                                        #
        # ------------------------------------------------------------------ #
        n_vertices = 0
        n_faces = 0
        has_normals = False
        has_colors = False
        has_faces = False

        # We track which fields appear in the vertex element, in order,
        # so we can correctly index each column when reading vertex data.
        vertex_properties = []   # list of property names in declaration order

        in_vertex_element = False
        in_face_element = False
        header_end_idx = 0

        for idx, line in enumerate(lines):
            line_stripped = line.strip()
            tokens = line_stripped.split()

            if line_stripped == "end_header":
                header_end_idx = idx
                break

            if not tokens:
                continue

            if tokens[0] == "element":
                # Reset which element section we're in
                in_vertex_element = False
                in_face_element = False
                if tokens[1] == "vertex":
                    n_vertices = int(tokens[2])
                    in_vertex_element = True
                elif tokens[1] == "face":
                    n_faces = int(tokens[2])
                    has_faces = True
                    in_face_element = True

            elif tokens[0] == "property" and in_vertex_element:
                # Collect property names to know column layout
                prop_name = tokens[-1]   # last token is the name
                vertex_properties.append(prop_name)

        # Determine which optional fields exist from property names
        has_normals = "nx" in vertex_properties
        has_colors = "red" in vertex_properties

        # ------------------------------------------------------------------ #
        # Parse body                                                          #
        # ------------------------------------------------------------------ #
        start_vertices = header_end_idx + 1
        start_faces = start_vertices + n_vertices

        # --- Vertex data ---
        points  = np.zeros((n_vertices, 3), dtype=np.float64)
        normals = np.zeros((n_vertices, 3), dtype=np.float64) if has_normals else None
        colors  = np.zeros((n_vertices, 3), dtype=np.uint8)   if has_colors  else None

        # Build column index map from property name to column index
        prop_col = {name: i for i, name in enumerate(vertex_properties)}

        for i in range(n_vertices):
            tokens = lines[start_vertices + i].strip().split()

            points[i, 0] = float(tokens[prop_col["x"]])
            points[i, 1] = float(tokens[prop_col["y"]])
            points[i, 2] = float(tokens[prop_col["z"]])

            if has_normals:
                normals[i, 0] = float(tokens[prop_col["nx"]])
                normals[i, 1] = float(tokens[prop_col["ny"]])
                normals[i, 2] = float(tokens[prop_col["nz"]])

            if has_colors:
                colors[i, 0] = int(tokens[prop_col["red"]])
                colors[i, 1] = int(tokens[prop_col["green"]])
                colors[i, 2] = int(tokens[prop_col["blue"]])

        # --- Face data ---
        triangles = None
        if has_faces and n_faces > 0:
            triangles = np.zeros((n_faces, 3), dtype=np.int32)
            for i in range(n_faces):
                tokens = lines[start_faces + i].strip().split()
                # Format: <count> <v0> <v1> <v2>  (count is always 3 for triangles)
                triangles[i, 0] = int(tokens[1])
                triangles[i, 1] = int(tokens[2])
                triangles[i, 2] = int(tokens[3])

        return triangles, points, normals, colors
