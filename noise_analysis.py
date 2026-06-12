import math
from io import BytesIO
from pathlib import Path
import tarfile

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import scipy.ndimage as ndi

def fade_linear(t): return t
def fade_cubic(t):  return t**2 * (3 - 2*t)
def fade_quintic(t): return t**3 * (t * (t * 6 - 15) + 10)
def fade_heptic(t): return t**4 * (35 - 84*t + 70*t**2 - 20*t**3)

INTERPOLATORS = {
    1: fade_linear,
    3: fade_cubic,
    5: fade_quintic,
    7: fade_heptic,
}

def normalize_field(field):
    field = np.asarray(field, dtype=float)
    field -= np.nanmin(field)
    span = np.nanmax(field)
    if span > 0:
        field /= span
    return field


def load_raster_from_tar(archive_path, tif_name=None):
    archive_path = Path(archive_path)
    if not archive_path.exists():
        raise FileNotFoundError(f"Raster archive not found: {archive_path}")

    with tarfile.open(archive_path, 'r:gz') as tar:
        names = [name for name in tar.getnames() if name.lower().endswith('.tif') or name.lower().endswith('.tiff')]
        if not names:
            raise ValueError(f"No TIFF file found in archive: {archive_path}")
        if tif_name is None:
            tif_name = names[0]
        if tif_name not in names:
            raise ValueError(f"TIFF file '{tif_name}' not found in archive contents: {names}")

        member = tar.getmember(tif_name)
        with tar.extractfile(member) as extracted:
            data = extracted.read()
        with Image.open(BytesIO(data)) as img:
            img.load()
            field = np.asarray(img)

    return field


def resize_raster(field, target_shape):
    if field.shape == tuple(target_shape):
        return field
    zoom_y = target_shape[0] / field.shape[0]
    zoom_x = target_shape[1] / field.shape[1]
    return ndi.zoom(field.astype(float), (zoom_y, zoom_x), order=1)


def generate_raster_lattice(field, grid_x, grid_y):
    dy, dx = np.gradient(field.astype(float))
    y_idx = np.linspace(0, field.shape[0] - 1, grid_y + 1, dtype=int)
    x_idx = np.linspace(0, field.shape[1] - 1, grid_x + 1, dtype=int)
    U = dx[np.ix_(y_idx, x_idx)]
    V = dy[np.ix_(y_idx, x_idx)]
    magnitude = np.hypot(U, V)
    magnitude[magnitude == 0] = 1.0
    U /= magnitude
    V /= magnitude
    return np.dstack((U, V))


def generate_opentopo_raster(width, height, grid_x, grid_y, degree=5,
                             archive_path=None, tif_name=None, resample=True):
    if archive_path is None:
        archive_path = Path(__file__).with_name('rasters_AW3D30.tar.gz')

    raw_field = load_raster_from_tar(archive_path, tif_name=tif_name)
    if resample:
        raw_field = resize_raster(raw_field, (height, width))
    normalized_field = normalize_field(raw_field)
    gradients = generate_raster_lattice(normalized_field, grid_x, grid_y)
    print(f"Loaded OpenTopography raster from {archive_path} with shape {raw_field.shape}")
    return normalized_field, gradients

def generate_perlin_noise(width, height, grid_x, grid_y, degree=5):
    fade_func = INTERPOLATORS[degree]

    # generate the lattice of random normalized gradient vectors
    angles = np.random.rand(grid_y + 1, grid_x + 1) * 2 * np.pi
    gradients = np.dstack((np.cos(angles), np.sin(angles)))

    # Output the lattice to console
    print(f"Generated {grid_x+1}x{grid_y+1} Lattice of Normalized Gradient Vectors:")
    lattice_angles = np.arctan2(gradients[:, :, 1], gradients[:, :, 0])
    print(lattice_angles, "...\n")

    # xreate pixel coordinates
    x = np.linspace(0, grid_x, width, endpoint=False)
    y = np.linspace(0, grid_y, height, endpoint=False)
    xg, yg = np.meshgrid(x, y)

    # Modulo to get local cell coordinates [0, 1)
    xf = xg % 1
    yf = yg % 1

    # Integer coordinates for gradients
    x0 = xg.astype(int)
    y0 = yg.astype(int)
    x1 = x0 + 1
    y1 = y0 + 1

    # Distance vectors from cell corners
    d_00 = np.dstack((xf, yf))
    d_10 = np.dstack((xf - 1, yf))
    d_01 = np.dstack((xf, yf - 1))
    d_11 = np.dstack((xf - 1, yf - 1))

    # Dot products
    dot_00 = np.sum(gradients[y0, x0] * d_00, axis=2)
    dot_10 = np.sum(gradients[y0, x1] * d_10, axis=2)
    dot_01 = np.sum(gradients[y1, x0] * d_01, axis=2)
    dot_11 = np.sum(gradients[y1, x1] * d_11, axis=2)

    # interpolation i guess
    u = fade_func(xf)
    v = fade_func(yf)

    nx0 = dot_00 + u * (dot_10 - dot_00)
    nx1 = dot_01 + u * (dot_11 - dot_01)
    nxy = nx0 + v * (nx1 - nx0)

    return nxy, gradients

def _one_sided_nth_derivative(samples, h, order, side):
    """
    Estimate the n-th derivative at a seam using a one-sided finite
    difference stencil built from `order + 3` equally-spaced samples
    (samples[0] is the closest to the seam, spaced by h, going away
    from it on `side`).
    """
    n_pts = order + 3
    v = np.asarray(samples[:n_pts], dtype=float)
    sign = 1.0 if side == 'right' else -1.0
    offsets = sign * h * np.arange(1, n_pts + 1)

    A = np.vstack([offsets**k for k in range(n_pts)])
    b = np.zeros(n_pts)
    b[order] = math.factorial(order)
    c = np.linalg.solve(A, b)
    return c @ v


def test_continuity(noise_func, grid_x, grid_y, degree, order,
                     samples_per_cell=800, jump_factor=50.0, **noise_kwargs):
    if grid_x < 2:
        return True  # no interior seam to test, check uhh true-

    n_pts = order + 3
    samples_per_cell = max(samples_per_cell, 4 * n_pts)

    width = grid_x * samples_per_cell
    height = max(8, samples_per_cell // 50)

    field, _ = noise_func(width, height, grid_x, grid_y, degree=degree, **noise_kwargs)

    xs_cell = np.linspace(0, grid_x, width, endpoint=False)
    h = xs_cell[1] - xs_cell[0]

    seam_x = 1.0  # first interior grid line
    left_idx = np.where(xs_cell < seam_x)[0][-1]
    right_idx = left_idx + 1

    if left_idx + 1 < n_pts or right_idx + n_pts > width:
        return True  # not enough samples, assume continuous

    row = height // 2
    floor_pts = 1 + 3
    l1 = _one_sided_nth_derivative(field[row, left_idx::-1][:floor_pts], h, 1, 'left')
    r1 = _one_sided_nth_derivative(field[row, right_idx:right_idx + floor_pts], h, 1, 'right')
    floor = max(abs(l1 - r1), 1e-10)

    left_vals = field[row, left_idx::-1][:n_pts]
    right_vals = field[row, right_idx:right_idx + n_pts]

    left_deriv = _one_sided_nth_derivative(left_vals, h, order, 'left')
    right_deriv = _one_sided_nth_derivative(right_vals, h, order, 'right')

    diff = abs(left_deriv - right_deriv)

    return diff < jump_factor * floor


#frac
def generate_fbm_noise(width, height, grid_x, grid_y, degree=5,
                        octaves=5, persistence=0.5, lacunarity=2.0):
    nxy = np.zeros((height, width))
    amplitude = 1.0
    max_amplitude = 0.0
    base_gradients = None

    for o in range(octaves):
        freq_x = grid_x * (lacunarity ** o)
        freq_y = grid_y * (lacunarity ** o)
        gx = max(1, int(round(freq_x)))
        gy = max(1, int(round(freq_y)))

        octave_noise, octave_gradients = generate_perlin_noise(
            width, height, gx, gy, degree=degree
        )

        if o == 0:
            base_gradients = octave_gradients

        nxy += amplitude * octave_noise
        max_amplitude += amplitude
        amplitude *= persistence

    #normalize so the amplitude is comparable to a single Perlin layer
    nxy /= max_amplitude

    return nxy, base_gradients

def analyze_noise(noise_func, width=400, height=400, grid_x=4, grid_y=4,
                   degree=5, title_prefix="Noise", continuity=True,
                   display_degree=False, **noise_kwargs):
    noise, gradients = noise_func(width, height, grid_x, grid_y,
                                   degree=degree, **noise_kwargs)

    # Calculate sequential derivatives up through the 8th, and label each
    # order's continuity using an analytic test (one-sided finite
    # differences across an interior cell seam, applied directly to the
    # noise field) rather than a fixed lookup table. All derivatives are
    # computed and plotted regardless of continuity, so the visual decay
    # of the field beyond a discontinuity is still visible.
    # this sounds so ai wallahi
    derivatives = [noise]
    statuses = [None]  # base field has no continuity status of its own
    current_field = noise
    target_derivatives = 8  # guess bro

    for i in range(1, target_derivatives + 1):
        dy, dx = np.gradient(current_field)
        current_field = np.sqrt(dx**2 + dy**2)
        derivatives.append(current_field)

        if continuity:
            is_continuous = test_continuity(noise_func, grid_x, grid_y, degree, order=i,
                                            **noise_kwargs)
        else:
            is_continuous = None
        statuses.append(is_continuous)

    # ccalculate Laplacian of the original noise
    # np.gradient(f) -> (df/dy, df/dx)
    dy, dx = np.gradient(noise)
    d2y, _ = np.gradient(dy)   # d/dy of df/dy -> d2f/dy2
    _, d2x = np.gradient(dx)   # d/dx of df/dx -> d2f/dx2
    laplacian = d2x + d2y      # matches Laplacian f = d2f/dx2 + d2f/dy2

    # lattice
    num_plots = len(derivatives) + 2
    ncols = int(np.ceil(num_plots / 2))
    nrows = 2

    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows))
    axes_flat = axes.flatten()

    # lattice stuff
    ax = axes_flat[0]
    Y, X = np.mgrid[0:gradients.shape[0], 0:gradients.shape[1]]
    U = gradients[:, :, 0]
    V = gradients[:, :, 1]
    lattice_angles = np.arctan2(V, U)
    ax.quiver(X, Y, U, V, lattice_angles, cmap='coolwarm', pivot='tail')
    ax.set_xticks(np.arange(gradients.shape[1]))
    ax.set_yticks(np.arange(gradients.shape[0]))
    ax.grid(True, color='gray', linestyle='-')
    ax.set_title("Lattice Gradients")
    ax.set_aspect('equal')
    ax.invert_yaxis()

    # noise
    axes_flat[1].imshow(derivatives[0], cmap='coolwarm')
    title_base = title_prefix
    if display_degree:
        title_base = f"{title_prefix} (Deg {degree})"
    axes_flat[1].set_title(title_base)
    axes_flat[1].axis('off')

    # d/dx
    for i in range(1, len(derivatives)):
        if statuses[i] is None:
            status = "N/A"
        else:
            status = "Continuous" if statuses[i] else "FAILS"
        axes_flat[i + 1].imshow(derivatives[i], cmap='coolwarm')
        axes_flat[i + 1].set_title(f"Deriv {i} ({status})")
        axes_flat[i + 1].axis('off')

    # laplacian
    laplacian_idx = len(derivatives) + 1
    axes_flat[laplacian_idx].imshow(laplacian, cmap='coolwarm')
    axes_flat[laplacian_idx].set_title("Laplacian")
    axes_flat[laplacian_idx].axis('off')

    #hide unused
    for j in range(laplacian_idx + 1, len(axes_flat)):
        axes_flat[j].axis('off')

    fig.suptitle(f"{title_prefix} Analysis")
    plt.tight_layout()
    plt.savefig(f"{title_prefix.lower().replace(' ', '_')}_analysis.png", dpi=100)
    plt.show()
    plt.close(fig)


#main
if __name__ == "__main__":
    CHOSEN_DEGREE = 1

    print(f"--- Analyzing Perlin Noise with {CHOSEN_DEGREE}-Degree Polynomial Interpolation ---")
    analyze_noise(generate_perlin_noise, width=300, height=300, grid_x=5, grid_y=5,
                   degree=CHOSEN_DEGREE, title_prefix="Perlin Noise",
                   display_degree=True)

    print("--- Analyzing fBm Noise ---")
    analyze_noise(generate_fbm_noise, width=300, height=300, grid_x=5, grid_y=5,
                   degree=CHOSEN_DEGREE, title_prefix="fBm Noise",
                   display_degree=False,
                   octaves=5, persistence=0.5, lacunarity=2.0)

    archive_path = Path(__file__).with_name('rasters_AW3D30.tar.gz')
    print("--- Analyzing OpenTopography Raster Data ---")
    analyze_noise(generate_opentopo_raster, width=300, height=300, grid_x=5, grid_y=5,
                   degree=CHOSEN_DEGREE, title_prefix="OpenTopography Raster",
                   display_degree=False, continuity=False, archive_path=archive_path)