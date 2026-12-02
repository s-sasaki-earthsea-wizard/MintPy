"""Test where save_kmz.py puts the pixels of a geocoded file on the globe.

Each test writes a small file with a few marked pixels, runs save_kmz.py on it, finds the
marks in the overlay image of the KMZ file, and converts their positions into latitude and
longitude with the LatLonBox, as Google Earth does. A mark must land where its pixels are.
"""
import io
import zipfile

import numpy as np
import pytest
from lxml import etree
from matplotlib import pyplot as plt
from scipy import ndimage

from mintpy.cli import save_kmz
from mintpy.utils import writefile

LENGTH, WIDTH = 240, 300
MARK_SIZE = 3     # size of a mark in pixels, on a side
MARK_VALUE = 0.01 # m/year, shown as 1 cm/year

# upper left pixel of the marks: 3 x 3 marks, from next to the edges to the center
MARKS = [(row, col)
         for row in (2, 118, LENGTH - 2 - MARK_SIZE)
         for col in (2, 148, WIDTH - 2 - MARK_SIZE)]


def _latlon_meta():
    """Metadata of a grid in latitude / longitude, with pixels of about 80 m."""
    return {
        'FILE_TYPE': 'velocity',
        'UNIT'     : 'm/year',
        'LENGTH'   : str(LENGTH),
        'WIDTH'    : str(WIDTH),
        'X_FIRST'  : '-113.2',
        'Y_FIRST'  : '35.5',
        'X_STEP'   : '0.00088',
        'Y_STEP'   : '-0.00072',
        'X_UNIT'   : 'degrees',
        'Y_UNIT'   : 'degrees',
    }


GRIDS = {
    'latlon': _latlon_meta(),
}


def _run_save_kmz(tmp_path, meta, marks, ref_yx=None, opts=()):
    """Write a file with the marks, run save_kmz.py on it and read the overlay back.

    Returns: snwe - list of 4 float, south, north, west and east of the LatLonBox
             img  - 3D np.ndarray in size of (img_length, img_width, 4), overlay image in RGBA
    """
    data = np.full((LENGTH, WIDTH), np.nan, dtype=np.float32)
    for row, col in marks:
        data[row:row + MARK_SIZE, col:col + MARK_SIZE] = MARK_VALUE

    meta = {**meta}
    if ref_yx is not None:
        meta['REF_Y'], meta['REF_X'] = str(ref_yx[0]), str(ref_yx[1])

    data_file = str(tmp_path / 'velocity.h5')
    kmz_file = str(tmp_path / 'velocity.kmz')
    writefile.write(data, out_file=data_file, metadata=meta)
    save_kmz.main([data_file, '-o', kmz_file, '--dpi', '200', '--vlim', '0', '2', *opts])

    with zipfile.ZipFile(kmz_file) as fz:
        kml_file = [x for x in fz.namelist() if x.endswith('.kml')][0]
        overlay = etree.fromstring(fz.read(kml_file)).find('.//{*}GroundOverlay')
        box = overlay.find('{*}LatLonBox')
        snwe = [float(box.find('{*}' + x).text) for x in ['south', 'north', 'west', 'east']]
        assert box.find('{*}rotation') is None
        img_file = overlay.find('{*}Icon/{*}href').text
        img = plt.imread(io.BytesIO(fz.read(img_file)), format='png')

    return snwe, img


def _find_blobs(flag, meta, snwe):
    """Find the blobs in the overlay image and locate them in the data matrix.

    Parameters: flag - 2D np.ndarray in bool, pixels of the overlay image to look at
                meta - dict, metadata of the data file
                snwe - list of 4 float, south, north, west and east of the LatLonBox
    Returns:    rows - 1D np.ndarray, row    of the center of each blob in the data matrix
                cols - 1D np.ndarray, column of the center of each blob in the data matrix
                       both in pixels from the upper left corner of the matrix
    """
    # center of the blobs in the image, in pixels from its upper left corner
    label, num_blob = ndimage.label(flag)
    centers = np.array(ndimage.center_of_mass(flag, label, range(1, num_blob + 1))) + 0.5

    # image --> lat/lon: the image is stretched over the LatLonBox
    S, N, W, E = snwe
    lats = N - centers[:, 0] / flag.shape[0] * (N - S)
    lons = W + centers[:, 1] / flag.shape[1] * (E - W)

    # lat/lon --> data matrix
    ys, xs = lats, lons
    rows = (ys - float(meta['Y_FIRST'])) / float(meta['Y_STEP'])
    cols = (xs - float(meta['X_FIRST'])) / float(meta['X_STEP'])

    return rows, cols


@pytest.mark.parametrize('grid', GRIDS.keys())
def test_overlay_position(tmp_path, grid):
    """The marked pixels are shown where they are."""
    meta = GRIDS[grid]
    snwe, img = _run_save_kmz(tmp_path, meta, MARKS, opts=['--noreference'])
    rows, cols = _find_blobs(img[:, :, 3] > 0.5, meta, snwe)
    assert rows.size == len(MARKS)

    # offset of each mark in pixels of the data matrix: the closest blob - the mark
    offsets = []
    for row, col in MARKS:
        d_row = rows - (row + MARK_SIZE / 2)
        d_col = cols - (col + MARK_SIZE / 2)
        ind = np.argmin(np.hypot(d_row, d_col))
        offsets.append([d_row[ind], d_col[ind]])
    offsets = np.array(offsets)

    # the overlay image has several pixels per pixel of the data matrix, hence the fraction
    assert np.abs(offsets).max() < 0.2, f'offsets in (row, col):\n{offsets}'


@pytest.mark.parametrize('grid', GRIDS.keys())
def test_reference_point_position(tmp_path, grid):
    """The marker of the reference point is shown on the reference pixel."""
    meta = GRIDS[grid]
    ref_yx = (60, 220)
    snwe, img = _run_save_kmz(tmp_path, meta, MARKS[:1], ref_yx=ref_yx)

    # the marker is black, unlike the marks
    flag = (img[:, :, 3] > 0.5) & (img[:, :, :3].max(axis=2) < 0.5)
    rows, cols = _find_blobs(flag, meta, snwe)
    assert rows.size == 1

    offset = np.array([rows[0] - (ref_yx[0] + 0.5), cols[0] - (ref_yx[1] + 0.5)])
    assert np.abs(offset).max() < 0.2, f'offset in (row, col): {offset}'
