---
name: magpylib-material-response
description: >-
  Use when writing, reviewing, or debugging Python code in which magnetic
  materials respond to a field — soft iron, yokes, shields, flux concentrators,
  pole pieces, susceptibility, demagnetization, saturation, B-H curves — on top
  of Magpylib, even when the user never says "material response". Covers
  choosing between solve_face_charge, solve_cells and solve_fem, setting
  susceptibility and BHCurve, UniformField, reading the solved model, forces,
  error bars, field_matrix for many solves read at the same points, and STEP
  files in and out. Names changed in 0.9 and the old ones went in 0.15: code
  written from memory with apply_demag, H_ext or bh_curve fails, and reading a
  solved model in the wrong place gives a wrong field, so use this skill before
  writing the code.
license: BSD-3-Clause
---

# Magpylib-Material-Response

Official skill for Magpylib-Material-Response 0.x, shipped inside the package
and versioned with it. Prefer it over recalled API knowledge: the names in this
skill are from 0.16, and the package is in alpha. For the field computation
itself (`getB`, sources, paths, sensors), use Magpylib's own skill, shipped in
the `magpylib` package from 6.2. The examples continue from each other.

Check the installed version before writing code:

```python
import magpylib_material_response as mmr

mmr.__version__
```

## Quick reference

- Units are SI, as in Magpylib: metres, tesla, amperes, A/m.
- A model is a `magpy.Collection`. A part with a `susceptibility` responds; a
  magnet without one stays fixed.
- Solve with one of three functions, see [Which solver](#which-solver). Each
  returns a solved model that `magpy.getB` reads. The model you pass stays
  unsolved: reading it gives the field without the response, with no warning.
- A uniform applied field is a [`UniformField`](#a-model) in the collection.
- One solve is one position: paths are refused, so loop over positions and solve
  each, unlike in plain Magpylib.
- Check the answer with an error bar, see [How accurate](#how-accurate).
- Forces on a magnet or a coil: `magpy.getFT`, see
  [Forces and torques](#forces-and-torques).
- Many solves of the same parts, read at the same points: build a
  [`field_matrix`](#many-solves-read-at-the-same-points) once.
- `to_json(*objects)` saves models and results as a JSON string, and
  `from_json(text)` reads them back, always as a list.
- [STEP files](#step-files): `fem.from_step` reads a part, `fem.to_step` writes
  the magnets.
- Read [Gotchas](#gotchas) before reading a field inside a part or on its
  surface.

## Names before 0.9

The old names warned from 0.9 and are gone since 0.15: they raise an
`AttributeError` or `ImportError`, `demag_kwargs=` a `TypeError`, and `H_ext`,
on a part, a collection or in a saved file, a `ValueError` that names
`UniformField`. The last two rows changed with no warning. Write the new ones.

| Before 0.9                       | Now                                                      |
| -------------------------------- | -------------------------------------------------------- |
| `demag.apply_demag`              | `solve_cells`                                            |
| `face_charge.apply_face_charge`  | `solve_face_charge`                                      |
| `fem.fem_solve`, `fem.fem_study` | `solve_fem`, `study_fem`                                 |
| `convergence.mesh_study`         | `study_cells`                                            |
| `demag_kwargs=`                  | `solve_kwargs=`                                          |
| `part.H_ext = (0, 0, 0.1)`       | `UniformField(B=(0, 0, 0.1))`                            |
| `solved_by == "demag"`           | `solved_by == "cells"`                                   |
| `fem_solution.getB(one_row)[0]`  | `fem_solution.getB(one_row)`: now `(3,)`, so `[0]` is Bx |

`H_ext` left its field out of `getB` of the result; `UniformField` includes it.
It also stayed in the global frame, where a `UniformField` turns with its
parent, and it could differ between parts, where one `UniformField` acts on
every part.

## A model

```python
import magpylib as magpy
import numpy as np
from magpylib_material_response import BHCurve, UniformField, solve_face_charge

magnet = magpy.magnet.Cuboid(
    polarization=(0, 0, 1.2), dimension=(0.01, 0.01, 0.005), position=(0, 0, 0.0055)
)
plate = magpy.magnet.Cuboid(polarization=(0, 0, 0), dimension=(0.04, 0.04, 0.006))
plate.susceptibility = 1000  # soft iron; the magnet, with none, is fixed
model = magpy.Collection(magnet, plate, UniformField(B=(0.01, 0, 0)))

solved = solve_face_charge(model)
B = magpy.getB(solved, [(0, 0, 0.012), (0, 0, 0.02)])  # (2, 3)
```

Any Magpylib magnet can be a part. A tube is a `CylinderSegment` with
`dimension=(r_in, r_out, h, 0, 360)`, its angles in degrees.

`susceptibility` is set on a part or on a collection above it, and the nearest
value wins. A collection's value reaches every magnet below it, drive magnets
too, which then respond: set it on a collection of soft parts only, or set
`susceptibility = 0` on a magnet to keep it fixed. It takes one of:

| Value               | Meaning                                                      |
| ------------------- | ------------------------------------------------------------ |
| `1000`              | Constant χ, µr = 1 + χ                                       |
| `(1000, 1000, 19)`  | Along the part's own axes; turns with it                     |
| `BHCurve(H=H, B=B)` | Follows a curve, H in A/m and B in T (B, not J), from (0, 0) |

A magnet's recoil permeability µrec is `susceptibility = µrec - 1`, beside its
`polarization`. A plain table of (H, B) rows is accepted, then raises at the
solve: name the columns.

```python
H = np.r_[0.0, np.geomspace(1e-2, 1e6, 200)]
mu0H = magpy.mu_0 * H
iron = BHCurve(H=H, B=1000 * mu0H / (1 + 1000 * mu0H / 1.6) + mu0H)  # Js = 1.6 T
```

To know whether a part saturates, solve it linear first with face charge and
read each sheet's `mean_polarization`: past the curve's knee, it does. End the
table well into saturation: past its last point, J stays at its last value.

What drives a part is every other source in the collection: magnets, currents,
and any number of `UniformField(B=...)` or `UniformField(H=...)`, which add up;
the example's is there only to show one. Other sources, such as a `Dipole`,
drive in `solve_face_charge` only. A source outside the collection is not seen:
adding it to `getB` afterwards adds its field without the parts' response.

A coil of several windings comes from one turn: `move_grid_along_polyline`
sweeps a winding pack along it, one polyline per wire. The pack is `(u, v)` per
wire, relative to the turn's start, in the frame `cross_section_frame(turn)`
returns: `u` along the turn's vector area made perpendicular to its first
segment `t`, and `v = t x u`. For a coil turn, `u` is its axis and `v` points
outward, wherever the turn sits. A straight polyline needs `axis=`, and `angle=`
turns the pack about `t`, in degrees.

```python
from magpylib_material_response.polyline import (
    create_polyline_fillet,
    move_grid_along_polyline,
)

h = 0.014  # a square turn round a 20 mm core, starting mid-edge
square = [(0, h, 0), (0, h, h), (0, -h, h), (0, -h, -h), (0, h, -h), (0, h, 0)]
turn = create_polyline_fillet(square, max_radius=0.006, N=6)
pack = [(a, b) for a in (-0.0022, 0, 0.0022) for b in (0.0011, 0.0033)]
wires = move_grid_along_polyline(turn, pack)  # (6, n, 3)
coil = magpy.Collection(
    *(magpy.current.Polyline(current=25, vertices=w) for w in wires)
)
```

## Which solver

| Use                 | When                                                |
| ------------------- | --------------------------------------------------- |
| `solve_face_charge` | Linear, uniform parts: the default choice. No mesh  |
| `solve_cells`       | A `BHCurve`, per-axis χ, or χ that varies in a part |
| `solve_fem`         | To check the other two, with the `fem` extra        |

```python
from magpylib_material_response import solve_cells
from magpylib_material_response.meshing import mesh_uniform

core = magpy.magnet.Cuboid(polarization=(0, 0, 0), dimension=(0.01, 0.01, 0.01))
core.susceptibility = iron
saturating = magpy.Collection(core, UniformField(B=(0, 0, 1.0)))

solved = solve_cells(mesh_uniform(saturating, 5))  # odd: see Gotchas
J = [c.polarization for c in solved.sources_all if hasattr(c, "polarization")]
```

- `solve_face_charge(model)` solves at `level=3`, or, with a warning, at the
  highest level whose unknowns fit `max_unknowns` (20,000); past it at level 1,
  or at a `level` you pass, it refuses. A higher `level` has finer panels. Start
  magnet arrays and thin sheets at `level=2`, and add `refine=1` for thin walls
  that shield. It refuses a `BHCurve`, per-axis χ and paths. In a loop that only
  changes what drives the parts, `reuse=True` and then `reuse=previous` keep the
  factorization; `reuse` cannot go with `refine`. For a CAD export
  (`TriangularMesh`) with bores or fillets, pass `widen_curves=True`: its facets
  lie inside the curves, an error no level removes; it is off by default because
  a mesh may be the real shape.
- `solve_cells` solves the cells it is given, so mesh first: `mesh_uniform`,
  `mesh_all`, `mesh_Cuboid`, `mesh_Cylinder`, `voxelize`, and
  `mesh_TriangularMesh` with the `tetgen` extra. A magnet left unmeshed is one
  cell. `mesh_uniform(model, n)` cuts every part that responds into cells of one
  size, `n` across the thinnest part, so a thin wall makes many: a tube 36 mm
  across and 40 mm long, with a 3 mm wall, is 12,480 cells at 3 across and
  57,955 at 5, minutes and gigabytes to solve. Count `len(meshed.sources_all)`
  before solving. It returns a solved copy, or None with `inplace=True`.
- `solve_fem(model, order=3)` meshes by itself. Start at order 3: with a
  `BHCurve`, order 2 can stop with "did not settle". Pass `observers=` to refine
  the mesh where you read. It returns a `FemSolution`: one source holding the
  field of the whole model, drives included, so do not add the model's magnets
  or coils to it. It has no `sources_all`, and cannot be pickled or saved. It
  refuses overlapping parts, a current through a part or through the hole of a
  ring magnet, an open current path, an open `TriangularMesh` and a
  `TriangleSheet`.

## Many solves, read at the same points

In a loop that solves the same parts again with only their drive changed, a
`field_matrix` gives the sheets' field at fixed points by one product instead of
a `getB`: 0.4 ms against 25 ms for a plate at 2,601 points. Build the
`FieldMatrix` once, from the first solve's sheets, and add the other sources'
field with `getB`.

```python
from magpylib_material_response.face_charge import ChargeSheet, field_matrix


def sheets_of(solved):
    return [s for s in solved.sources_all if isinstance(s, ChargeSheet)]


points = np.column_stack([np.linspace(-0.02, 0.02, 9), np.zeros(9), np.full(9, 0.015)])
first = solve_face_charge(model, reuse=True)
fm = field_matrix(sheets_of(first), points)
magnet.polarization = (0, 0, 1.0)  # only a drive changes
later = solve_face_charge(model, reuse=first)
sheets = sheets_of(later)
others = [s for s in later.sources_all if not any(s is k for k in sheets)]
B = fm(sheets) + magpy.getB(others, points, sumup=True)  # (9, 3)
```

- It refuses sheets with another mesh or pose, never giving a wrong field: a
  part that moved, another `level`, `refine`, or a cuboid magnet near enough a
  part for its panels to follow the magnet, within 20 % of the smaller one's
  largest half-side. Build a new one then.
- It holds `3 × points × unknowns` numbers: 62 MB for 2,601 points around a
  plate at level 1. `dtype=np.float32` halves that, within 1e-6 of the peak near
  the sheets but up to 4e-3 of the field far away.
- It keeps no sheets and no solve: `fm()` reads the build's sheets only while
  they exist, so pass the sheets.

## How accurate

Never report a field from one mesh as if it were exact. Refine, and read the
error.

```python
from magpylib_material_response import compare, study_cells

points = np.array([(0.012, 0, 0), (0, 0, 0.012)])
study = study_cells(saturating, points, (3, 5, 9))
study.errors  # (2,)
```

`study.error` is the estimated relative error of the finest mesh over all the
points, and `study.errors` that of each point. `study_cells` refines the mesh,
`study_face_charge` the panel level (2, 3, 4 by default) and `study_fem` the
order, and `compare(a, b)` sets two studies side by side. Errors are relative to
the field read, which includes a `UniformField`, so they look small where that
dominates: pass a function of the solved model to study the quantity you need.
All of these compare models with models, so a measurement is still the final
check.

## Forces and torques

`magpy.getFT(sources, targets, meshing=n)` gives the force and the torque on
each target from the sources:

- **The sources** are everything that acts on the target: the parts' sheets or
  cells, and every other magnet, coil and `UniformField`. The solved model holds
  them all, and the target too, whose force on itself is not zero once cut into
  cells: subtract it. `mesh_all` cuts the target too: then subtract its cells,
  not the magnet.
- **The target** is what the solve left as it was: a magnet without a
  `susceptibility`, or a current. A `ChargeSheet` cannot be a target.
- **`meshing`** cuts the target into that many cells: double it until the force
  holds.

```python
solved = solve_face_charge(model)
force, torque = np.subtract(
    magpy.getFT(solved, magnet, meshing=2000),
    magpy.getFT(magnet, magnet, meshing=2000),  # its force on itself
)
```

With the sheets alone, the torque here would be -3.4 mN m instead of +0.6: the
`UniformField` turns the magnet. The torque is about the target's centroid, or
`pivot=`. A `FemSolution` holds the target's field too: subtract it the same
way.

## STEP files

Both need the `fem` extra.

- `fem.from_step("part.step", polarization=(0, 0, 0))` reads a file of one
  solid, in millimetres, as a `TriangularMesh` in metres whose exact solid
  `solve_fem` meshes.
- `fem.to_step(model, "magnets.step")` writes the magnets to one STEP file, in
  millimetres, for a CAD or FE tool: one body each, named by its `style.label`,
  numbered if it repeats, else `Cuboid_1` and so on. Geometry only, no
  magnetization. It skips objects with no volume, with a warning, writes a
  magnet on a path at the path's end, and refuses an open `TriangularMesh`.

## Gotchas

- **Do not read exactly on a part's surface or on a boundary between cells.** A
  point on a shared surface counts as inside both sides, with no warning:
  between cells J comes out 2, 4 or 8 times too large, and B is far off or NaN.
  A 10 mm cube with χ = 10 in 0.1 T, 6 cells across, reads 0.107 T at its centre
  and 0.29 T 1 µm off it along all three axes. An odd `n` in `mesh_uniform` is
  not enough: it counts across the thinnest part only, so a 24 × 24 × 4 mm plate
  at 3 across is 18 × 18 × 3 cells, and reads NaN on its axis. Give odd counts
  on every axis with `mesh_Cuboid(part, (nx, ny, nz))`, or read a fraction of a
  cell off along every axis: a step along one axis can stay on another, as (0,
  0, 1e-6) does.
- **Inside a part solved by face charge,** `getB` gives µ0 H, not B, and `getJ`
  and `getM` give 0, each with a warning. For B inside, use `solve_cells` or
  `solve_fem`. The mean polarization is on each sheet,
  `sheet.mean_polarization`.
- **A magnet's copy leaves its parent behind,** and the `susceptibility` it
  inherited from it: the copy is fixed, silently if it has a polarization and
  another part still responds. Set it on the copy, or copy the collection:
  `collection.copy()` and `sheet.part` keep it.
- **Solve the original model, not a result.** A result's polarizations hold the
  response, which a new solve counts as remanence. It warns, unless the cells
  were copied out of it one by one. A sheet's `part` holds the magnet it was
  solved from, at the sheet's pose, to rebuild a model from a face-charge
  result.
- **Changing a solved model does not solve it again,** moving it or setting a
  `UniformField` on it. B moves with it, while the response stays that of the
  old position. Solve per position: paths are refused.
- **`solved.sources_all` holds the coils and fields too.** Filter before reading
  `.polarization` or `.volume`.
- **Remanence adds to a curve:** a part's `polarization` stays fixed and the
  curve's J adds to it, so 1 T of remanence on a curve saturating at 1.5 T
  reaches 2.5 T. Leave `polarization` at zero on a saturating part.
- **A curve whose J = B - µ0 H passes 5 T warns:** H and B swapped, or the wrong
  units. H in kA/m is not caught, so check that H is in A/m.
- **Thin curved cells:** `solve_cells` on a thin ring of cylinder segments at
  high χ can be far off: inside a thin ring beside a magnet, the field was still
  several times off at the finest mesh tried. Use face charge if it is linear,
  else check with `solve_fem`.
- **Parts closer than 0.5 % of the smaller one's largest half-side:** face
  charge is 1 to 4 % off near the gap, and finite elements cannot judge it
  either.
- **Thin sheets** cost face charge about 10 area / thickness² unknowns at level
  2, so a square sheet 40 times wider than thick is near the 20,000 limit. Flat
  cuboid cells are the alternative: `mesh_Cuboid(sheet, (nx, ny, nz))`, solved
  with `interaction="newell"` and checked by refining.
- **A sharp knee can stop the iteration:** a curve rising within about 100 A/m
  can raise "did not converge" or "did not settle", at any order. Give it more
  points or a gentler rise, or beside a strong magnet try `solver="direct"`.
- **`move_grid_along_polyline` took an absolute grid before 0.12.** A grid with
  as many columns as the polyline now raises: give the pack as `(u, v)`,
  relative to the polyline's start, as in [A model](#a-model).
