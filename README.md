# Experiments: Image of Two Quadratic Functions

This folder contains a small standalone mode for classifying the image of two
inhomogeneous quadratic functions

\[
F(x)=\left(x^\top \Theta_1 x+\theta_1^\top x,\;
          x^\top \Theta_2 x+\theta_2^\top x\right),
\qquad x\in\mathbb R^n.
\]

The implementation follows the constructive classification in `v3/main.tex`:

- if the joint range is **nonconvex**, it returns the explicit canonical shape;
- if the joint range is **convex**, it returns a Shor SDP lifted formulation.

## Files

- `image.py` — classifier and command-line interface.
- `test_image.py` — unit tests.
- `example.py` — small demonstration of the classifier modes.
- `mccormick_compare.py` — numerical comparison between parabolic/SDP tight sets and the projected RLT relaxation.
- `results_mccormick.json` — output from the latest full comparison run, if present.
- `mccormick_ratio_table.py` — shifted-geometric-mean summary table generator for the RLT comparison.
- `results_ratio_table.json`, `results_ratio_table.tex` — latest ratio-table outputs, if present.
- `parabola.json` — one-dimensional nonconvex parabola example.
- `solid.json` — solid parabolic nonconvex example.
- `readme.MD` — earlier short notes.

## Input format

The CLI takes a JSON file:

```json
{
  "Theta1": [[...]],
  "theta1": [...],
  "Theta2": [[...]],
  "theta2": [...]
}
```

Requirements:

- `Theta1`, `Theta2` must be symmetric square matrices of the same dimension.
- `theta1`, `theta2` must be vectors of matching length.

## Output modes

### 1. Nonconvex mode

If the classifier finds a candidate direction satisfying the nonconvexity
conditions, it outputs

```json
{
  "status": "nonconvex",
  "shape_type": "parabola | solid_parabolic_region | punctured_plane_axis | plane_missing_negative_ray",
  "canonical_shape": "...",
  "d": [...],
  "d_perp": [...],
  "D": [[...], [...]],
  "c": [...],
  "m_plus": ..., 
  "m_minus": ..., 
  "Delta": ..., 
  "t1": ..., 
  "t2": ...
}
```

The interpretation is

\[
F(\mathbb R^n)=D(\widetilde S+c),
\]

where `canonical_shape` describes \(\widetilde S\).

The supported nonconvex shapes are:

1. `parabola`
   \[
   \widetilde S=\{(y_1,y_2):y_1=y_2^2/\Delta\},\quad \Delta<0.
   \]
2. `solid_parabolic_region`
   \[
   \widetilde S=\{(y_1,y_2):y_1\ge y_2^2/\Delta\},\quad \Delta<0.
   \]
3. `punctured_plane_axis`
   \[
   \widetilde S=\mathbb R^2\setminus\{(y_1,0):y_1\ne0\}.
   \]
4. `plane_missing_negative_ray`
   \[
   \widetilde S=\mathbb R^2\setminus\{(y_1,0):y_1<0\}.
   \]

The output also includes `candidate_reports`, which show both candidate
directions and why a candidate was discarded, e.g. `m_minus != 1` or
`Delta > 0 or t2 == 0`.

### 2. Convex mode

If no candidate certifies nonconvexity, the output is

```json
{
  "status": "convex",
  "reason": "...",
  "sdp_formulation": {...}
}
```

The SDP formulation is the closed Shor lift:

\[
\overline{S}=
\overline{\left\{
(y_1,y_2):
\exists X,x,
\begin{pmatrix}X&x\\x^\top&1\end{pmatrix}\succeq0,
\; y_i=\langle\Theta_i,X\rangle+\theta_i^\top x,
\; i=1,2
\right\}}.
\]

The closure is written explicitly because linear images of unbounded
spectrahedra need not be closed.

## Dependencies

Use the `pyscipopt` conda environment. The comparison script uses PySCIPOpt
for RLT support LPs and also uses `shapely`, `cvxpy`, and `scs`:

```bash
conda run -n pyscipopt python -m pip install shapely cvxpy scs
```

## Running tests

Use the `pyscipopt` conda environment:

```bash
conda run -n pyscipopt python -m unittest discover -s experiments -p 'test_*.py'
conda run -n pyscipopt python -m unittest discover -s experiments/tests -p 'test_*.py'
```

Expected result:

```text
Ran 4 tests
OK

Ran 30 tests
OK
```

## Running examples

Parabola example:

```bash
conda run -n pyscipopt python experiments/image.py experiments/parabola.json
```

Solid parabolic region example:

```bash
conda run -n pyscipopt python experiments/image.py experiments/solid.json
```

Run all demonstration cases, including the convex SDP output:

```bash
conda run -n pyscipopt python experiments/example.py
```

## RLT comparison mode

`mccormick_compare.py` compares a tight set in the two-dimensional range space
against the projection of the first-level box RLT relaxation for variables
`x in [0,1]^n`.

For each generated instance, the script builds:

1. `H_rlt`: the projected RLT relaxation for the lifted variables
   `X_ij = x_i x_j`.
2. `H_tight`: either
   - a parabolic convex-hull model for nonconvex joint-range subcases, or
   - an SDP support-sampled model for the convex joint-range subcase.
3. The ratio
   \[
   \rho =
   \frac{\operatorname{area}(H_{\rm tight}\cap H_{\rm rlt})}
        {\operatorname{area}(H_{\rm rlt})}.
   \]

A smaller `rho` means the tight parabolic/SDP model cuts away more of the
projected RLT relaxation. A value near `1` means the projection of the
RLT relaxation is already close to the sampled tight set for that instance.

### Supported comparison subcases

The default sweep uses fixed base seed `1`, dimensions `n = 3,4,5,6,7,8`,
five instances per subcase, and the following subcases:

- `4a`, `4b` — two containment-case configurations from Theorem 4.
- `6i-a`, `6i-b`, `6ii-a`, `6ii-b` — four interior-apex configurations from
  Theorem 6.
- `convex-sdp` — convex joint-range instances, where the tight set is sampled
  through the Shor SDP lift using CVXPY/SCS.

### Running the comparison

Smoke run:

```bash
conda run -n pyscipopt python experiments/mccormick_compare.py \
  --n 3 \
  --subcases 4a 6i-a convex-sdp \
  --per 1 \
  --seed 1 \
  --out /tmp/mccormick_smoke.json
```

Full default run:

```bash
conda run -n pyscipopt python experiments/mccormick_compare.py
```

Equivalent explicit full run:

```bash
conda run -n pyscipopt python experiments/mccormick_compare.py \
  --n 3 4 5 6 7 8 \
  --subcases 4a 4b 6i-a 6i-b 6ii-a 6ii-b convex-sdp \
  --per 5 \
  --seed 1 \
  --out experiments/results_mccormick.json
```

Each accepted instance prints a line like:

```text
[n=3 subcase=6i-a k=0] rho = 0.6666
```

The JSON output contains one row per accepted instance. Important fields are:

- `n`, `subcase`, `trial` — dimension, subcase, and accepted trial index.
- `seed` — deterministic attempt seed used to initialize the RNG for that row.
- `instance` — generated quadratic data and the half-space offset used for the
  comparison frame. Its nested `seed` field matches the reproducible attempt
  seed.
- `tight_set` — `parabolic` or `sdp`.
- `Delta` — parabolic invariant for nonconvex cases; `null` for `convex-sdp`.
- `area_mc` — area of the projected RLT relaxation. The field keeps the older
  code name for compatibility with existing JSON outputs.
- `area_tight` — area of the sampled tight-set polygon.
- `area_inter` — area of `H_tight ∩ H_rlt`.
- `rho` — the reported area ratio.

Rows with degenerate polygons or zero RLT area are skipped in the default sweep;
if returned directly by `compare_instance`, they contain `rho: null` and a
`reason` field.

### Ratio summary table

The shifted-geometric-mean ratio table is generated with the same fixed base
seed `1`:

```bash
conda run -n pyscipopt python experiments/mccormick_ratio_table.py \
  --n 3 4 5 6 7 8 \
  --subcases 4a 4b 6i-a 6i-b 6ii-a 6ii-b convex-sdp \
  --per 10 \
  --seed 1 \
  --max-attempts 400 \
  --tex-out experiments/results_ratio_table.tex \
  --json-out experiments/results_ratio_table.json
```

The columns are ordered as:

1. `4a`
2. `4b`
3. `6i-a`
4. `6i-b`
5. `6ii-a`
6. `6ii-b`
7. `convex-sdp`

Latest generated table:

```tex
\begin{tabular}{rrrrrrrr}
\toprule
$n$ & 1 & 2 & 3 & 4 & 5 & 6 & 7 \\
\midrule
3 & 0.7581 & 1.0000 & 0.4895 & 0.7168 & 0.3922 & 0.7841 & 0.3298 \\
4 & 0.8503 & 1.0000 & 0.4259 & 0.6636 & 0.4211 & 0.6014 & 0.2821 \\
5 & 0.8479 & 1.0000 & 0.1697 & 0.7036 & 0.2684 & 0.2919 & 0.2185 \\
6 & 0.8094 & 1.0000 & 0.3306 & 0.8343 & 0.3047 & 0.3364 & 0.2335 \\
7 & 0.8286 & 1.0000 & 0.1800 & 0.6913 & 0.3522 & 0.1739 & 0.4031 \\
8 & 0.8434 & 1.0000 & 0.2038 & 0.7345 & 0.2492 & 0.1082 & 0.2206 \\
\bottomrule
\end{tabular}
```

## Python API

```python
from image import classify_quadratic_image

result = classify_quadratic_image(
    Theta1=[[1.0, 0.0], [0.0, -1.0]],
    theta1=[0.0, 0.0],
    Theta2=[[0.0, 0.0], [0.0, 0.0]],
    theta2=[0.0, 1.0],
)

print(result.status)
print(result.shape_type)
```

## Current limitations

- The code is intended as an experimental illustration, not a numerically robust
  production classifier or benchmarking framework.
- The classifier uses dense linear algebra and a fixed tolerance.
- The comparison script approximates projected sets by support-function samples
  and polygon operations; reported areas are numerical approximations.
- The `convex-sdp` branch uses CVXPY/SCS and may be sensitive to unbounded
  support directions, solver tolerances, and support-sampling resolution.
- The sparse-lift convention from the manuscript is not implemented here:
  `Theta_i` are treated as full symmetric matrices and
  `trace(Theta_i @ X)` is used.
