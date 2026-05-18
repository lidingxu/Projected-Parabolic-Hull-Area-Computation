# Quadratic Image Classifier Experiments

This folder contains a small experimental classifier for the image of two
inhomogeneous quadratic functions

\[
F(x)=\bigl(x^\top\Theta_1x+\theta_1^\top x,\;x^\top\Theta_2x+\theta_2^\top x\bigr).
\]

The code follows the constructive classification described in `v3/main.tex`.

## Files

- `image.py` — classifier and JSON CLI.
- `test_image.py` — unit tests.
- `parabola.json` — example with a one-dimensional parabolic image.
- `solid.json` — example with a solid parabolic nonconvex image.

## Output behavior

### Nonconvex cases

For nonconvex images, `image.py` returns:

- `status = "nonconvex"`,
- the canonical shape type,
- `Delta`, `t1`, `t2`, inertia `(m_plus, m_minus)`,
- the direction matrix `D = [d, d_perp]`,
- translation `c`,
- per-candidate diagnostic reports.

The image is represented as

\[
F(\mathbb R^n)=D(\widetilde S+c).
\]

### Convex cases

For convex images, `image.py` returns:

- `status = "convex"`,
- the reason the image is classified as convex,
- `sdp_formulation`, the closed Shor SDP lift:

\[
\overline{S} = \overline{\{ y : \exists X,x,
\begin{pmatrix}X&x\\x^\top&1\end{pmatrix}\succeq0,
 y_i=\langle\Theta_i,X\rangle+\theta_i^\top x\}}.
\]

The closure is included because the linear image of the unbounded Shor
spectrahedron need not be closed.

## Run tests

Use the project conda environment requested for these experiments:

```bash
conda run -n pyscipopt python -m unittest discover -s experiments -p 'test_*.py'
```

## Run examples

```bash
conda run -n pyscipopt python experiments/image.py experiments/parabola.json
conda run -n pyscipopt python experiments/image.py experiments/solid.json
```

## Input format

```json
{
  "Theta1": [[...]],
  "theta1": [...],
  "Theta2": [[...]],
  "theta2": [...]
}
```

Matrices must be symmetric and have the same dimension. Vectors must have the
matching length.
