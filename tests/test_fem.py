from __future__ import annotations

import copy
import pickle

import magpylib as magpy
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

pytest.importorskip("ngsolve")

from magpylib_material_response import UniformField, from_json, to_json
from magpylib_material_response.fem import (
    _solve,
    from_step,
    solve_fem,
    study_fem,
    to_step,
)

B_EXT = 0.01


@pytest.mark.slow
@pytest.mark.parametrize(
    ("chi", "polarization", "rotvec", "field"),
    [
        (1000.0, (0, 0, 0), (0, 0, 0), (0, 0, B_EXT)),
        ((1000.0, 10.0, 0.5), (0.3, 0, 1.0), (0.4, -0.3, 0.6), (B_EXT, 0, B_EXT)),
    ],
    ids=["soft", "anisotropic-magnet-turned"],
)
def test_sphere_matches_the_exact_field(chi, polarization, rotvec, field):
    """A sphere magnetizes uniformly: (I + chi/3) J = chi B_ext + J_r, and outside
    it is a dipole. Observers near it and far beyond the meshed ball, whose
    field comes through the Kelvin transform."""
    a = 0.005
    sphere = magpy.magnet.Sphere(
        diameter=2 * a,
        polarization=polarization,
        position=(0.001, -0.002, 0.0005),
        orientation=Rotation.from_rotvec(rotvec),
    )
    sphere.susceptibility = chi
    model = magpy.Collection(sphere, UniformField(B=field))
    rot = sphere.orientation.as_matrix()
    chi_global = rot @ np.diag(np.broadcast_to(chi, 3)) @ rot.T
    J = np.linalg.solve(
        np.eye(3) + chi_global / 3,
        chi_global @ np.array(field) + sphere.orientation.apply(polarization),
    )
    dipole = magpy.misc.Dipole(
        moment=J * 4 / 3 * np.pi * a**3 / magpy.mu_0, position=sphere.position
    )
    rng = np.random.default_rng(0)
    directions = rng.normal(size=(60, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    distances = np.r_[rng.uniform(1.2, 3, 40), rng.uniform(5, 20, 20)] * a
    observers = sphere.position + directions * distances[:, None]

    study = study_fem(model, observers, (2, 3, 4), maxh=0.35 * a)

    exact = dipole.getB(observers)
    error = np.linalg.norm(study.estimate - field - exact) / np.linalg.norm(exact)
    assert error < study.error < 0.05
    moment_error = np.linalg.norm(study.solution.moment - dipole.moment)
    assert moment_error < 1e-4 * np.linalg.norm(dipole.moment)
    assert study.solution.solved_by == "fem"


def test_cube_converges_to_the_polarizability_from_above():
    """Helsing and Perfekt (2013): 3.644305 times its volume for a cube of
    infinite susceptibility, 1 / (1/3.644305 + 1e-6) at 1e6. The finite-element
    moment is an upper bound, so it falls toward it with the order. Turned, so
    that its edges are not along the axes."""
    a = 0.01
    cube = magpy.magnet.Cuboid(
        dimension=(a, a, a),
        polarization=(0, 0, 0),
        position=(0.002, 0, -0.001),
        orientation=Rotation.from_rotvec((0.3, -0.2, 0.5)),
    )
    cube.susceptibility = 1e6
    model = magpy.Collection(
        cube, UniformField(B=cube.orientation.apply((0, 0, B_EXT)))
    )

    study = study_fem(model, lambda s: s.moment, (2, 3, 4), edge_layers=3)

    alphas = np.linalg.norm(study.values, axis=1) * magpy.mu_0 / (B_EXT * a**3)
    exact = 1 / (1 / 3.644305 + 1e-6)
    assert np.all(np.diff(alphas) < 0)
    assert alphas[-1] > exact
    assert alphas[-1] / exact - 1 < study.error < 0.01


def _icosahedron(radius):
    g = (1 + 5**0.5) / 2
    v = np.array(
        [
            (-1, g, 0),
            (1, g, 0),
            (-1, -g, 0),
            (1, -g, 0),
            (0, -1, g),
            (0, 1, g),
            (0, -1, -g),
            (0, 1, -g),
            (g, 0, -1),
            (g, 0, 1),
            (-g, 0, -1),
            (-g, 0, 1),
        ],
        dtype=float,
    )
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9)]
    faces += [(5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2)]
    faces += [(3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10)]
    faces += [(8, 6, 7), (9, 8, 1)]
    return magpy.magnet.TriangularMesh(
        vertices=radius * v / np.linalg.norm(v[0]), faces=faces, polarization=(0, 0, 0)
    )


@pytest.mark.parametrize(
    "make",
    [
        lambda: magpy.magnet.Cylinder(dimension=(0.01, 0.01), polarization=(0, 0, 0)),
        lambda: magpy.magnet.CylinderSegment(
            dimension=(0.003, 0.005, 0.01, 20, 140), polarization=(0, 0, 0)
        ),
        lambda: magpy.magnet.Tetrahedron(
            vertices=[(0, 0, 0), (0.01, 0, 0), (0, 0.01, 0), (0, 0, 0.01)],
            polarization=(0, 0, 0),
        ),
        lambda: magpy.magnet.Tetrahedron(
            vertices=[(0, 0, 0), (0, 0.01, 0), (0.01, 0, 0), (0, 0, 0.01)],
            polarization=(0, 0, 0),
        ),
        lambda: _icosahedron(0.005),
    ],
    ids=["cylinder", "segment", "tetrahedron", "tetrahedron-reversed", "icosahedron"],
)
def test_every_shape_solves(make):
    """Each shape takes its own path into a solid. A reversed tetrahedron came
    out inside-out and vanished from the mesh; an icosahedron, with five edges
    at each corner, broke netgen's edge layers."""
    soft = make()
    soft.susceptibility = 1000
    model = magpy.Collection(soft)
    model.add(UniformField(B=(0, 0, B_EXT)))

    with pytest.warns(UserWarning, match="Two orders give no error estimate"):
        study = study_fem(model, lambda s: s.moment, (1, 2))

    assert np.all(study.values[:, 2] > 0)


def test_sensors_are_read_in_their_own_frames():
    """As magpylib and study_cells read them: solve_fem, FemSolution.getB and
    study_fem took positions only, and failed on a sensor."""
    model = magpy.Collection(
        _cube(),
        magpy.magnet.Cuboid(
            dimension=(1, 1, 1), polarization=(0, 0, 1), position=(2, 0, 0)
        ),
    )
    sensor = magpy.Sensor(pixel=[(0, 0, 0), (0.2, 0, 0)], position=(1, 0, 1.2))
    sensor.rotate_from_angax(30, "z")
    solution = solve_fem(model, 1, observers=sensor, edge_layers=0)
    at_pixels = solution.getB(sensor.orientation.apply(sensor.pixel) + sensor.position)
    np.testing.assert_allclose(
        solution.getB(sensor), sensor.orientation.inv().apply(at_pixels), atol=1e-15
    )
    np.testing.assert_array_equal(
        solution.getB(magpy.Collection(sensor.copy())), solution.getB(sensor)
    )
    with pytest.warns(UserWarning, match="Two orders give no error estimate"):
        study = study_fem(model, sensor, (1, 2), edge_layers=0)
    np.testing.assert_allclose(study.values[-1], study.solution.getB(sensor))


@pytest.mark.parametrize("driven_by", ["uniform field", "coil"])
def test_a_solution_is_a_magpylib_source(driven_by):
    """magpylib's getB, getH, getJ and getM read it like any solved model, and J
    is the exact one of a sphere, with or without a current in the model."""
    sphere = magpy.magnet.Sphere(diameter=0.01, polarization=(0, 0, 0))
    sphere.susceptibility = 10.0
    if driven_by == "uniform field":
        model, B0 = magpy.Collection(sphere, UniformField(B=(0, 0, 0.1))), 0.1
    else:
        coil = magpy.current.Circle(current=2e5, diameter=2.0)
        model, B0 = magpy.Collection(sphere, coil), coil.getB((0, 0, 0))[2]
    centre, air = (0, 0, 0), (0, 0, 0.02)
    solution = solve_fem(model, 3)

    J = 10 * B0 / (1 + 10 / 3)
    np.testing.assert_allclose(magpy.getJ(solution, centre), (0, 0, J), atol=0.01 * J)
    np.testing.assert_allclose(
        magpy.getM(solution, centre), magpy.getJ(solution, centre) / magpy.mu_0
    )
    np.testing.assert_array_equal(magpy.getJ(solution, air), 0)
    np.testing.assert_array_equal(magpy.getJ(solution, (0, 0, 100.0)), 0)
    # B and H differ by J alone, inside and out
    points = [centre, air]
    np.testing.assert_allclose(
        magpy.getB(solution, points) - magpy.mu_0 * magpy.getH(solution, points),
        magpy.getJ(solution, points),
        atol=1e-12,
    )

    other = magpy.magnet.Cuboid(
        dimension=(0.001,) * 3, polarization=(0, 0, 1), position=(0.05, 0, 0)
    )
    np.testing.assert_allclose(
        magpy.getB(magpy.Collection(solution, other), air),
        solution.getB(air) + other.getB(air),
    )
    with pytest.raises(AttributeError):
        solution.copy(order=1)  # the solved field belongs to its order
    moved = solution.copy().move((0.03, 0, 0))
    assert moved.solved_by == "fem"
    np.testing.assert_allclose(moved.getB((0.03, 0, 0.02)), solution.getB(air))
    np.testing.assert_array_equal(solution.position, (0, 0, 0))
    with pytest.raises(TypeError, match="cannot be saved"):
        pickle.dumps(solution)


def test_edge_layers_match_across_faces(monkeypatch):
    """On this cuboid, an observer above it made NGSolve's edge layers leave a
    prism's square face against two triangles, which no assembly accepts
    (#98); the mesh is made again at the next grading."""
    checks = []
    conforming = _solve._conforming
    monkeypatch.setattr(
        _solve,
        "_conforming",
        lambda mesh: checks.append(conforming(mesh)) or checks[-1],
    )
    box = magpy.magnet.Cuboid(
        dimension=(1.0935e-3, 1.4e-3, 0.8991e-3), polarization=(0, 0, 0)
    )
    box.susceptibility = 100
    model = magpy.Collection(box)
    model.add(UniformField(B=(B_EXT, 0, 0)))
    observer = np.array([(0, 0, 2e-3)])

    solution = solve_fem(model, order=2, observers=observer)

    if checks[0]:
        pytest.skip("netgen meshed this cuboid matching at the first grading here")
    assert checks[-1]
    assert np.all(np.isfinite(solution.getB(observer)))


def test_kept_solutions_stay_valid():
    """Every order curves the shared mesh; a solution kept from a study reads its
    field on its own geometry afterwards. A lone observer gets one error."""
    sphere = magpy.magnet.Sphere(diameter=0.01, polarization=(0, 0, 0))
    sphere.susceptibility = 1000
    model = magpy.Collection(sphere)
    model.add(UniformField(B=(0, 0, B_EXT)))
    observers = np.array([(0, 0, 0.008), (0.007, 0, 0.002)])
    kept = []

    def keep(solution):
        kept.append((solution, solution.getB(observers)))
        return solution.moment

    study_fem(model, keep, (1, 2, 3))

    for solution, at_solve in kept:
        np.testing.assert_allclose(solution.getB(observers), at_solve, rtol=1e-12)
    assert study_fem(model, observers[0], (1, 2, 3)).errors.shape == (1,)


def test_no_source_gives_no_field():
    """No remanence and no applied field: a zero field, as from solve_cells."""
    sphere = magpy.magnet.Sphere(diameter=0.01, polarization=(0, 0, 0))
    sphere.susceptibility = 1000

    solution = solve_fem(magpy.Collection(sphere), 2)

    np.testing.assert_array_equal(solution.moment, 0)
    np.testing.assert_array_equal(solution.getB((0, 0, 0.008)), 0)


def _overlapping():
    cubes = [
        magpy.magnet.Cuboid(
            dimension=(1, 1, 1), polarization=(0, 0, 1), position=(0.5 * i, 0, 0)
        )
        for i in range(2)
    ]
    for cube in cubes:
        cube.susceptibility = 0
    return magpy.Collection(cubes)


def _magnet():
    magnet = magpy.magnet.Cuboid(dimension=(1, 1, 1), polarization=(0, 0, 1))
    magnet.susceptibility = 0
    return magpy.Collection(magnet)


def _loop(*vertices):
    """A closed Polyline of 1 A through `vertices`, back to the first."""
    return magpy.current.Polyline(current=1, vertices=[*vertices, vertices[0]])


def _soft(make, chi):
    part = make()
    part.susceptibility = chi
    return part


def _cube(position=(0, 0, 0)):
    return _soft(
        lambda: magpy.magnet.Cuboid(
            dimension=(1, 1, 1), polarization=(0, 0, 0), position=position
        ),
        10,
    )


def _ring():
    return _soft(
        lambda: magpy.magnet.CylinderSegment(
            dimension=(2, 3, 2, 0, 360), polarization=(0, 0, 0)
        ),
        1000,
    )


def _wired_magnet():
    """A wire straight through a magnet: its field is given in the air only."""
    return magpy.Collection(
        _cube(), _loop((-2, 0, 0), (2, 0, 0), (2, 0, 3), (-2, 0, 3))
    )


def _crossing_wire():
    """A wire crossing a magnet between its vertices: none of them is inside."""
    return magpy.Collection(
        _cube(), _loop((-1, 0, 0), (5, 0, 0), (5, 0, 4), (-1, 0, 4))
    )


def _clipped_corner():
    """A wire cutting 0.06 off a cube's corner, under the coarse spacing."""
    return magpy.Collection(
        _cube(), _loop((1.56, -0.6, 0), (-0.6, 1.56, 0), (-3, -3, 0))
    )


def _wired_tetrahedron():
    tetrahedron = _soft(
        lambda: magpy.magnet.Tetrahedron(
            vertices=[(0, 0, 0), (2, 0, 0), (0, 2, 0), (0, 0, 2)],
            polarization=(0, 0, 0),
        ),
        10,
    )
    return magpy.Collection(
        tetrahedron, _loop((0.3, 0.3, -1), (0.3, 0.3, 1), (-2, 0.3, 1), (-2, 0.3, -1))
    )


def _open_wire():
    wire = magpy.current.Polyline(current=1, vertices=[(0, 0, 5), (0, 0, 50)])
    return magpy.Collection(_ring(), wire)


def _sheet():
    sheet = magpy.current.TriangleSheet(
        vertices=[(5, 0, 0), (6, 0, 0), (5, 1, 0)],
        faces=[(0, 1, 2)],
        current_densities=[(1, 0, 0)],
    )
    return magpy.Collection(_cube(), sheet)


def _lid_off():
    """A tetrahedron's mesh without its fourth triangle: open."""
    mesh = magpy.magnet.TriangularMesh(
        polarization=(0, 0, 0),
        vertices=[(0, 0, 0), (2, 0, 0), (0, 2, 0), (0, 0, 2)],
        faces=[(0, 2, 1), (0, 1, 3), (0, 3, 2)],
        check_open="ignore",
        reorient_faces=False,
    )
    mesh.susceptibility = 10
    return mesh


def _linked_ring():
    """A loop through a soft ring's hole: its field circulates in the ring and
    has no potential there."""
    return magpy.Collection(
        _ring(), _loop((0, 0, -50), (0, 0, 50), (50, 0, 50), (50, 0, -50))
    )


def _lead_beside_a_coil():
    """1 A through a ring's hole beside a coil of 8,000 A that links nothing."""
    coil = magpy.current.Circle(current=8000, diameter=20, position=(0, 0, 10))
    lead = _loop((0, 0, -50), (0, 0, 50), (50, 0, 50), (50, 0, -50))
    return magpy.Collection(_ring(), coil, lead)


def _closed_core():
    """A coil round one bar of a closed square core: its current links the
    core however short the coil is."""
    bars = [
        magpy.magnet.Cuboid(dimension=d, polarization=(0, 0, 0), position=p)
        for d, p in (
            ((20, 4, 4), (0, -8, 0)),
            ((20, 4, 4), (0, 8, 0)),
            ((4, 12, 4), (-8, 0, 0)),
            ((4, 12, 4), (8, 0, 0)),
        )
    ]
    core = magpy.Collection(*bars)
    core.susceptibility = 1000
    coil = magpy.current.Circle(current=10, diameter=8, position=(0, -8, 0))
    coil.rotate_from_angax(90, "y")
    return magpy.Collection(core, coil)


def _band_round_a_cube():
    """A closed strip round a cube, 1 mm wide."""
    phi = np.linspace(0, 2 * np.pi, 25)[:-1]
    ring = np.column_stack([1.5 * np.cos(phi), 1.5 * np.sin(phi), np.zeros(24)])
    vertices = np.stack([ring, ring + np.array([0, 0, 1])], axis=1).reshape(-1, 3)
    strip = magpy.current.TriangleStrip(
        current=1, vertices=np.concatenate([vertices, vertices[:2]])
    )
    return magpy.Collection(_cube(), strip)


@pytest.mark.parametrize(
    "model",
    [
        # a coil hugging a ring from outside, 1e-4 apart, goes through no hole
        lambda: magpy.Collection(
            _ring(), magpy.current.Circle(current=1, diameter=6.0002)
        ),
        lambda: magpy.Collection(
            _ring(), magpy.current.Circle(current=1, diameter=2, position=(6, 0, 0))
        ),
        # cubes touching along an edge: the edge adds loops round no hole
        lambda: magpy.Collection(
            _cube(),
            _cube((1, 1, 0)),
            magpy.current.Circle(current=1, diameter=0.5, position=(3, 0, 0)),
        ),
        _band_round_a_cube,
    ],
    ids=[
        "coil-hugging-a-ring",
        "coil-beside-a-ring",
        "cubes-on-an-edge",
        "band-round-a-cube",
    ],
)
def test_solves_currents_that_link_nothing(model):
    observer = np.array([(0, 0, 5)])
    solution = solve_fem(model(), 1, observers=observer, edge_layers=0)
    assert np.all(np.isfinite(solution.getB(observer)))


@pytest.mark.parametrize("air_first", [True, False])
def test_magnet_faces_know_their_outward_normal(air_first):
    """A magnet face is named by the side the magnet is on, so that its normal
    can be turned outward of the magnet whichever region netgen puts first:
    the outward normal integrates x . n to three times the volume."""
    import ngsolve as ng  # noqa: PLC0415
    from netgen.occ import Box, Glue, OCCGeometry, Pnt, Sphere  # noqa: PLC0415

    box = Box(Pnt(-1, -1, -1), Pnt(1, 1, 2)).mat("part0")
    box.faces.name = "surface"
    air = (Sphere(Pnt(0, 0, 0), 5) - box).mat("air")
    ngmesh = OCCGeometry(Glue([air, box] if air_first else [box, air])).GenerateMesh(
        maxh=1
    )
    assert _solve._name_magnet_faces(ngmesh) == 1
    mesh = ng.Mesh(ngmesh)
    x = ng.CF((ng.x, ng.y, ng.z))
    normal = _solve.outward(mesh, 1)
    flux = ng.Integrate(ng.InnerProduct(x, normal) * ng.ds("magnet_.*"), mesh)
    assert flux == pytest.approx(3 * 2 * 2 * 3, rel=1e-9)


def test_a_far_coil_acts_as_a_uniform_field():
    """A loop of 1 m round a model of 10 mm drives it as a uniform field does,
    to its own unevenness over the model, about 1e-5. With the currents the
    magnets take the total potential, with a UniformField the reduced one.
    Two soft cubes touch across the field's direction, a magnet sits beside
    them, and the field is read outside and inside them."""
    loop = magpy.current.Circle(current=B_EXT / magpy.mu_0, diameter=1.0)

    def model(*currents):
        cubes = [
            magpy.magnet.Cuboid(
                dimension=(0.005,) * 3, polarization=(0, 0, 0), position=(0, 0, z)
            )
            for z in (-0.0025, 0.0025)
        ]
        for cube in cubes:
            cube.susceptibility = 1000
        magnet = magpy.magnet.Cuboid(
            dimension=(0.003,) * 3, polarization=(0, 0, 0.5), position=(0, 0.006, 0)
        )
        magnet.susceptibility = 0.05
        return magpy.Collection(*cubes, magnet, *currents)

    # above the cubes, 0.1 mm inside the upper one, where the lift of the
    # applied potential lives, and in the magnet
    observers = np.array([(0, 0, 0.008), (0, 0, 0.0049), (0, 0.006, 0)])
    field = UniformField(B=magpy.getB(loop, np.zeros(3)))
    driven = solve_fem(model(loop), order=2, observers=observers)
    reference = solve_fem(model(field), order=2, observers=observers)

    scale = np.abs(reference.getB(observers)).max()
    np.testing.assert_allclose(
        driven.getB(observers) - loop.getB(observers),
        reference.getB(observers) - field.getB(observers),
        atol=2e-5 * scale,
    )
    np.testing.assert_allclose(
        driven.getH(observers) - loop.getH(observers),
        reference.getH(observers) - field.getH(observers),
        atol=2e-5 * scale / magpy.mu_0,
    )
    np.testing.assert_allclose(
        driven.moment, reference.moment, atol=1e-4 * np.abs(reference.moment).max()
    )


@pytest.mark.parametrize(
    ("model", "kwargs", "error", "match"),
    [
        (_wired_magnet, {}, ValueError, "runs through a magnet"),
        (_crossing_wire, {}, ValueError, "runs through a magnet"),
        (_clipped_corner, {}, ValueError, "runs through a magnet"),
        (_wired_tetrahedron, {}, ValueError, "runs through a magnet"),
        (_open_wire, {}, ValueError, "Open current paths"),
        (_sheet, {}, TypeError, "TriangleSheet"),
        (
            lambda: magpy.Collection(_lid_off(), UniformField(B=(0, 0, 0.01))),
            {},
            ValueError,
            "is open",
        ),
        (_linked_ring, {}, ValueError, "links a magnet"),
        (_lead_beside_a_coil, {}, ValueError, "1 A"),
        (_closed_core, {}, ValueError, "links a magnet"),
        (
            lambda: magpy.Collection(magpy.misc.Dipole(moment=(0, 0, 1))),
            {},
            TypeError,
            "Only magnets, currents",
        ),
        (
            lambda: magpy.Collection(
                magpy.misc.Triangle(
                    vertices=[(0, 0, 0), (1, 0, 0), (0, 1, 0)], polarization=(0, 0, 1)
                )
            ),
            {},
            TypeError,
            "with a volume",
        ),
        (_overlapping, {}, ValueError, "overlap"),
        (_magnet, {"edge_layers": -1}, ValueError, "edge_layers"),
        (_magnet, {"maxh": float("nan")}, ValueError, "maxh must be positive"),
        (
            _magnet,
            {"observer_maxh": 0.1, "observers": None},
            ValueError,
            "needs observers",
        ),
    ],
    ids=[
        "current-through-a-magnet",
        "current-crossing-a-magnet",
        "current-clipping-a-corner",
        "current-through-a-tetrahedron",
        "open-current",
        "sheet-current",
        "open-mesh",
        "current-through-a-ring",
        "lead-beside-a-strong-coil",
        "coil-round-a-closed-core",
        "dipole",
        "triangle",
        "overlap",
        "negative-edge-layers",
        "nan-maxh",
        "observer-maxh-without-observers",
    ],
)
def test_refuses_what_it_cannot_model(model, kwargs, error, match):
    kwargs = {"observers": [(0, 0, 5)], **kwargs}
    with pytest.raises(error, match=match):
        solve_fem(model(), 2, **kwargs)


# ── a part read from a STEP file (from_step) ───────────────────────────────


def _cylinder_step(folder):
    """A Ø10 x 8 mm cylinder written as a STEP file, by netgen's OpenCASCADE."""
    from netgen import occ  # noqa: PLC0415

    path = folder / "cylinder.step"
    occ.Cylinder(occ.Pnt(0, 0, -4), occ.Z, r=5, h=8).WriteStep(str(path))
    return path


@pytest.mark.slow
def test_from_step_solves_the_exact_solid(tmp_path):
    """Finite elements on a from_step part solve its exact solid: as the
    Cylinder itself, where its own triangles alone are 28 times further off."""
    B0 = np.array([0.004, 0.003, 0.008])
    obs = np.array(
        [
            (6e-3 * np.cos(a), 6e-3 * np.sin(a), z)
            for a in (0.1, 1.3, 2.9)
            for z in (-3e-3, 0, 3.5e-3)
        ]
    )

    def solved(src):
        src.susceptibility = 1000
        model = magpy.Collection(src, UniformField(B=B0))
        return solve_fem(model, order=3, observers=obs).getB(obs)

    part = from_step(_cylinder_step(tmp_path), polarization=(0, 0, 0))
    B = solved(magpy.magnet.Cylinder(polarization=(0, 0, 0), dimension=(10e-3, 8e-3)))
    own = np.linalg.norm(B - B0)
    exact = np.linalg.norm(solved(part) - B) / own  # 5e-4: the FEM's own error
    triangles = magpy.magnet.TriangularMesh(
        polarization=(0, 0, 0), vertices=part.vertices, faces=part.faces
    )
    faceted = np.linalg.norm(solved(triangles) - B) / own  # 1.5e-2
    assert exact < 2e-3
    assert faceted > 10 * exact


def test_from_step_keeps_its_solid_and_refuses(tmp_path):
    from netgen import occ  # noqa: PLC0415

    from magpylib_material_response.fem import _geometry  # noqa: PLC0415
    from magpylib_material_response.fem._step import exact_solid  # noqa: PLC0415
    from magpylib_material_response.meshing_utils import mask_inside  # noqa: PLC0415

    path = _cylinder_step(tmp_path)
    part = from_step(path, polarization=(0, 0, 0), facet_angle=7.5)
    assert len(part.faces) > len(from_step(path, polarization=(0, 0, 0)).faces)
    np.testing.assert_allclose(part.volume, np.pi * 25e-6 * 8e-3, rtol=5e-3)
    loaded = from_json(to_json(part))
    for kept in (
        copy.deepcopy(part),
        loaded[0] if isinstance(loaded, list) else loaded,
    ):
        assert len(exact_solid(kept).faces) == 3  # side, top, bottom: the solid
    two = tmp_path / "two.step"
    occ.Glue(
        [
            occ.Box(occ.Pnt(0, 0, 0), occ.Pnt(1, 1, 1)),
            occ.Box(occ.Pnt(2, 0, 0), occ.Pnt(3, 1, 1)),
        ]
    ).WriteStep(str(two))
    with pytest.raises(ValueError, match="2 solids"):
        from_step(two)
    with pytest.raises(ValueError, match="between 1 and 30"):
        from_step(path, facet_angle=45)
    with pytest.raises(ValueError, match="positive"):
        from_step(path, scale=-1e-3)
    with pytest.raises(ValueError, match="do not pass them"):
        from_step(path, vertices=part.vertices)
    from_step(path, polarization=(0, 0, 0), check_open="warn")  # ours to override

    # a point between a facet and the true surface is inside the part
    part = from_step(path, polarization=(0, 0, 0))
    T = part.vertices[part.faces]
    normal = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    side = np.abs(normal[:, 2]) < 1e-3 * np.linalg.norm(normal, axis=1)
    centre = T[side][0].mean(axis=0)  # on a side facet, inside the curve
    r = np.linalg.norm(centre[:2])
    gap = (*(centre[:2] * (r + 5e-3) / 2 / r), centre[2])  # facet to true surface
    assert not mask_inside(part, np.array([gap]))[0]
    assert _geometry.contains(part, np.array([gap]))[0]

    # changed vertices are no longer the solid's: the triangles, with a warning
    part.vertices = part.vertices * 2
    with pytest.warns(UserWarning, match="vertices changed"):
        assert exact_solid(part) is None


# ── a model written to a STEP file (to_step) ───────────────────────────────


def _read_step(path):
    """The solids of a STEP file by name: volume in mm³, centre in mm."""
    from netgen import occ  # noqa: PLC0415

    return {
        s.name: (s.mass, np.array([s.center.x, s.center.y, s.center.z]))
        for s in occ.OCCGeometry(str(path)).shape.solids
    }


def test_to_step_writes_each_magnet_where_it_is(tmp_path):
    """Every kind of magnet is one named body of its volume, where magpylib has
    it, in millimetres; a STEP part keeps its exact solid, and a magnet on a
    path is written at its end."""
    pol = (0, 0, 1)
    part = from_step(_cylinder_step(tmp_path), polarization=pol, position=(0, 0, 0.05))
    moved = magpy.magnet.Cylinder(polarization=pol, dimension=(0.01, 0.005))
    moved.rotate_from_angax(30, "x").move([(0, 0, 0.01), (0, 0, 0.02)], start="auto")
    magnets = {
        "cube": magpy.magnet.Cuboid(
            polarization=pol, dimension=(0.01, 0.02, 0.03), position=(0.05, 0, 0)
        ),
        "Cylinder_1": moved,
        "segment": magpy.magnet.CylinderSegment(
            polarization=pol,
            dimension=(0.002, 0.004, 0.003, 0, 90),
            position=(0, 0.03, 0),
        ),
        "ball": magpy.magnet.Sphere(polarization=pol, diameter=0.008).rotate_from_angax(
            40, "y"
        ),
        "tetra": magpy.magnet.Tetrahedron(
            polarization=pol,
            vertices=[(0, 0, 0), (0.01, 0, 0), (0, 0.01, 0), (0, 0, 0.01)],
            position=(0, -0.04, 0),
        ),
        "mesh": magpy.magnet.TriangularMesh.from_ConvexHull(
            polarization=pol, points=np.random.default_rng(0).random((20, 3)) * 0.01
        ),
        "part": part,
    }
    for label, magnet in magnets.items():
        if label != "Cylinder_1":
            magnet.style.label = label
    model = magpy.Collection(
        *list(magnets.values())[:3], magpy.Collection(*list(magnets.values())[3:])
    )
    with pytest.warns(UserWarning, match="1 of the magnets move"):
        written = to_step(model, tmp_path / "model.step")
    solids = _read_step(written)
    assert sorted(solids) == sorted(magnets)
    # magpylib's centroid of a triangle mesh is its vertices' mean, not its volume's
    T = magnets["mesh"].vertices[magnets["mesh"].faces]
    tets = np.einsum("ij,ij->i", T[:, 0], np.cross(T[:, 1], T[:, 2]))
    centre_of = {
        "mesh": tets @ T.sum(axis=1) / 4 / tets.sum() * 1e3,
        "part": np.array([0, 0, 50.0]),
    }
    volume_of = {"part": np.pi * 25 * 8}  # the STEP cylinder, not its triangles
    for label, magnet in magnets.items():
        volume, centre = solids[label]
        expected = centre_of.get(label, np.ravel(magnet.centroid)[-3:] * 1e3)
        np.testing.assert_allclose(
            volume, volume_of.get(label, magnet.volume * 1e9), rtol=1e-9
        )
        np.testing.assert_allclose(centre, expected, atol=1e-6)


def test_to_step_names_skips_and_refuses(tmp_path):
    """A repeated label is numbered, a closed mesh whose triangles share no
    vertex is written, and a path that changes the polarization only does not
    warn. Nothing to write, an open mesh and a missing folder raise, where
    netgen alone would write no file or a file without the body."""
    cube = magpy.magnet.Cuboid(polarization=(0, 0, 1), dimension=(0.01, 0.01, 0.01))
    loop = magpy.current.Circle(current=1, diameter=0.02)
    dipole = magpy.misc.Dipole(moment=(0, 0, 1))
    with pytest.warns(UserWarning, match="skipped Circle, Dipole, UniformField"):
        to_step([cube, loop, dipole, UniformField(B=(0, 0, 0.01))], tmp_path / "a.stp")
    assert list(_read_step(tmp_path / "a.stp")) == ["Cuboid_1"]

    poles = [cube.copy(position=(x, 0, 0)) for x in (0.02, 0.04, 0.06)]
    for pole, label in zip(poles, "PPQ", strict=True):
        pole.style.label = label
    poles[2].polarization = [(0, 0, 1), (0, 0, 2)]
    hull = magpy.magnet.TriangularMesh.from_ConvexHull(
        polarization=(0, 0, 1),
        points=np.array(np.meshgrid(*[[0, 0.01]] * 3)).reshape(3, -1).T,
    )
    corners = hull.vertices[hull.faces].reshape(-1, 3)
    unshared = magpy.magnet.TriangularMesh(
        polarization=(0, 0, 1),
        vertices=corners,
        faces=np.arange(len(corners)).reshape(-1, 3),
        check_open="ignore",
        check_disconnected="ignore",
        reorient_faces=False,
    )
    solids = _read_step(to_step([*poles, unshared], tmp_path / "b.step"))
    assert sorted(solids) == ["P_1", "P_2", "Q", "TriangularMesh_1"]
    np.testing.assert_allclose(solids["TriangularMesh_1"][0], 1000, rtol=1e-9)

    with (
        pytest.warns(UserWarning, match="skipped Circle"),
        pytest.raises(ValueError, match="No magnet with a volume"),
    ):
        to_step(magpy.Collection(loop), tmp_path / "c.step")
    with pytest.raises(ValueError, match="is open"):
        to_step([cube, _lid_off()], tmp_path / "d.step")
    with pytest.raises(FileNotFoundError):
        to_step(cube, tmp_path / "no folder" / "e.step")
