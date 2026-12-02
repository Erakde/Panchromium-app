"""Directions for the camera: along [uvw], straight at a plane (hkl), and which way is up."""
from pathlib import Path

import numpy as np
import pytest

from panchromium.core.directions import along, normal_to, view_up
from panchromium.core.structure import _lattice_from_params, load_cif

HERE = Path(__file__).parent
CUBIC = np.eye(3) * 5.64
HEXAGONAL = _lattice_from_params(3.0, 3.0, 5.0, 90, 90, 120)
TRICLINIC = _lattice_from_params(5.0, 6.0, 7.0, 75, 85, 100)


def test_along_an_axis_is_that_axis():
    for lattice in (CUBIC, HEXAGONAL, TRICLINIC):
        for i in range(3):
            uvw = np.eye(3, dtype=int)[i]
            assert np.allclose(along(lattice, uvw), lattice[i] / np.linalg.norm(lattice[i]))


def test_along_scales_away():
    assert np.allclose(along(TRICLINIC, (2, 2, 0)), along(TRICLINIC, (1, 1, 0)))
    assert np.allclose(along(TRICLINIC, (-1, 0, 1)), -along(TRICLINIC, (1, 0, -1)))


def test_cubic_plane_normal_is_the_same_direction():
    for ix in ((1, 0, 0), (1, 1, 0), (1, 1, 1), (2, -1, 3)):
        assert np.allclose(normal_to(CUBIC, ix), along(CUBIC, ix))


@pytest.mark.parametrize("lattice", [HEXAGONAL, TRICLINIC])
@pytest.mark.parametrize("hkl", [(1, 0, 0), (0, 1, 0), (1, 1, 0), (1, 1, 1), (1, -2, 3)])
def test_plane_normal_is_square_to_the_plane(lattice, hkl):
    """Every direction lying in the plane (hkl) is at right angles to its normal."""
    n = normal_to(lattice, hkl)
    h = np.asarray(hkl, float)
    # Two lattice directions [uvw] in the plane satisfy h·u + k·v + l·w = 0.
    in_plane = [w for w in np.eye(3) if abs(h @ w) < 1e-9]
    in_plane += [np.cross(h, w) for w in np.eye(3) if np.linalg.norm(np.cross(h, w)) > 0]
    assert in_plane
    for uvw in in_plane:
        assert abs(np.dot(n, uvw @ lattice)) < 1e-9


def test_hexagonal_basal_plane_looks_down_c():
    assert np.allclose(normal_to(HEXAGONAL, (0, 0, 1)), [0, 0, 1])
    assert not np.allclose(normal_to(HEXAGONAL, (1, 0, 0)), along(HEXAGONAL, (1, 0, 0)))


def test_up_is_c_or_b_and_square_to_the_line_of_sight():
    for lattice in (CUBIC, HEXAGONAL, TRICLINIC):
        c = lattice[2] / np.linalg.norm(lattice[2])
        for ix in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 1, 1), (1, -2, 3)):
            for d in (along(lattice, ix), normal_to(lattice, ix)):
                up = view_up(lattice, d)
                assert abs(np.linalg.norm(up) - 1) < 1e-9
                assert abs(np.dot(up, d)) < 1e-9
                if abs(np.dot(c, d)) < np.cos(np.radians(10)):
                    assert np.dot(up, c) > 0            # c points up the screen
    b = TRICLINIC[1] / np.linalg.norm(TRICLINIC[1])
    assert np.dot(view_up(TRICLINIC, along(TRICLINIC, (0, 0, 1))), b) > 0   # looking down c: b is up


def test_no_direction_is_an_error():
    with pytest.raises(ValueError, match="no direction"):
        along(CUBIC, (0, 0, 0))
    with pytest.raises(ValueError, match="no direction"):
        normal_to(CUBIC, (0, 0, 0))


def test_real_file_lattice():
    s = load_cif(HERE / "rutile.cif")
    d = along(s.lattice, (0, 0, 1))
    assert np.allclose(d, s.lattice[2] / np.linalg.norm(s.lattice[2]))


def test_perspective_distance_and_angle_agree():
    from panchromium.core.directions import (DEFAULT_DISTANCE, MAX_DISTANCE, MIN_DISTANCE, perspective_angle,
                                             perspective_distance)
    for k in (MIN_DISTANCE, 1.0, DEFAULT_DISTANCE, 7.5, MAX_DISTANCE):
        assert perspective_distance(perspective_angle(k)) == pytest.approx(k)
    assert perspective_angle(MIN_DISTANCE) > perspective_angle(DEFAULT_DISTANCE) > perspective_angle(MAX_DISTANCE)
    assert perspective_distance(30) == pytest.approx(1.866, abs=1e-3)      # VTK's own lens
    assert 0 < perspective_angle(MAX_DISTANCE) < 180 and perspective_angle(MIN_DISTANCE) < 180
