// Hex8 beam [0,10] x [0,0.4] x [0,0.8] with 30 x 6 x 3 elements, for the constraint tests.
// Regenerate beam_box.msh with tests/data/make_meshes.py (gmsh, MSH 4.1 ASCII).
SetFactory("OpenCASCADE");

L = 10.0;  // x
B = 0.4;   // y
H = 0.8;   // z

NX = 30;
NY = 6;
NZ = 3;

Box(1) = {0.0, 0.0, 0.0, L, B, H};

Transfinite Curve {9, 10, 11, 12} = NX + 1;
Transfinite Curve {2, 4, 6, 8} = NY + 1;
Transfinite Curve {1, 3, 5, 7} = NZ + 1;
Transfinite Surface {1:6};
Recombine Surface {1:6};
Transfinite Volume {1};

Physical Volume("domain", 1) = {1};
