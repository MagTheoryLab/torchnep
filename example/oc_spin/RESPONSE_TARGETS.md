# Grouped response supervision (TorchNEP)

Put `response.xyz` beside `train.xyz`, or pass an explicit `response_file`
path to `train_nep` or `train_nep_sharded`. Keep complete E/F/spin/MF labels;
virial is optional. Response observations are separate from the ordinary
training sampler. Put a frame in `train.xyz` too if its absolute labels
should contribute to the ordinary loss.

```text
lambda_spin_response 1
spin_response_target energy
spin_response_energy_scale 1e-6
joint_rank4 1
stage2 1
start_stage2 1
```

These are TorchNEP inputs, not new GPUMD/SNES keywords. The scale is eV/atom;
`1e-6` is 0.001 meV/atom, not a universal estimate of DFT noise. Set it from
the desired resolution and a defensible noise floor, not from an arbitrarily
small measured signal. Use float64 for very small energy differences.

`spin_response_target` selects:

* `mforce` (default): the existing mean-plus-centered rotation-generator
  Huber objective, normalized by each group's own uncentered target RMS
  (floor 1e-6). Each group needs at least three distinct coordinates,
  the same geometry and atom order, and varying spins.
* `energy`: the mean squared centered per-atom energy error divided by
  `spin_response_energy_scale**2`. Each group needs at least two frames,
  the same composition and atom order. Geometry can change: in that case
  it supervises the actual total energy difference, not a pure spin derivative.
* `both`: sum of the two group-balanced objectives. Rotation-group validity
  rules apply. The user must check E/MF consistency before choosing this mode;
  the code does not automatically declare DFT labels trustworthy.

Energy metadata example:

```text
response_probe=energy response_group=mae-parent-01 response_coordinate=0
```

For energy-only groups, the coordinate is an optional ordering label; it is
not used to generate derivative targets. Rotation uses the existing
`response_probe=rotation` and numeric path coordinate in radians.
No `spin_tangent` input is accepted.

Tangents use local sphere-log angular displacements and separate moment
magnitude differences. Resolved constant-rate great-circle rotations are
exact up to rounding; arbitrary paths still have finite-stencil error.
Antipodal pairs in nonzero stencils are ambiguous and rejected. A local
stencil touching zero uses Cartesian differences throughout, retaining
resolved longitudinal zero crossings (a refinement of GPUMD's pairwise
zero fallback). This v5 objective changes old training weights and tangents:
use weight-only fine tuning, not exact resume of a v4 response run. Group-local
normalization is not a noise filter; audit weak/noisy labels before use.

The energy residual is
`[(E_pred-E_ref)/N - mean_group((E_pred-E_ref)/N)] / scale`.
Groups, not individual frames or all pair combinations, have equal weight.
This removes a group-constant offset, not structural contributions that
vary within a group. It does not create missing short-wave or long-wave labels.

The total weight remains `lambda_spin_response`. Response supervision is
active in Stage 2, included in epoch evaluation and best-model selection.
Validation groups must be disjoint from training response groups and contain
compatible response scans. A ratio split keeps complete groups and profiles in
one partition, including with streamed DDP. Streamed DDP checks the actual
held-out frames against the response training set and scores the complete
holdout response groups. The grouped holdout indices, target, scale and file
content enter the exact resume contract. Older checkpoints without the grouped
split fingerprint need a fresh run or fine-tuning.

`joint_rank4` includes both ordinary and response residual Jacobians. Its
sketch uses signed square-root Huber residuals for the mforce branch, so its
squared norm matches the actual objective, including group/step weights.
DDP normalizes replicated response sketches to avoid multiplying curvature
by the number of ranks. It does not freeze descriptors or change scaler policy.

Response supervision alone is not a promise of reproducing L-BFGS refinement.
Ordinary rank4 training and frozen-descriptor L-BFGS use different update and
retention mechanisms. Compare their physical response scans and ordinary
quantity regression, not only their response loss.

## Production L-BFGS refinement

Use the usual `train_nep` entry with an existing matching **nep.txt**, float64,
and an empty output directory:

```python
from torchnep import train_nep
train_nep("nep.in", "train.xyz", finetune_from="initial_nep.txt",
          output_dir="refined", precision="float64", device="cuda",
          use_compile=False, restart=False)
```

Append to the matching architecture's `nep.in`:

```text
response_refine 1
response_refine_steps 2000
lambda_spin_response 1
spin_response_target energy
spin_response_energy_scale 1e-7
response_preserve_scale 5e-5 0.003 0.003
joint_rank4 0
```

The last scales are E in eV/atom, F in eV/Angstrom, and MF in eV/moment-unit.
They penalize drift from the starting model, not error against new labels.
These defaults reproduce the BFO reference protocol, not universal noise
tolerances. The parameter-change prior uses scale 0.1, one mean square per ANN
parameter tensor. `lambda_spin_response` weights only the response objective.

This explicitly selected final refinement replaces the epoch/Stage 2 Adam
schedule; it does not run automatically after ordinary training. Descriptors,
scaler, baseline and nonmagnetic element ANNs are fixed; only spin-active
element ANNs change. The model/head and inference format remain unchanged.
`joint_rank4 1` is rejected in this mode, not silently ignored. Ordinary
Adam/rank4 training supports all four response targets.

`train.xyz` supplies full energy retention and full E/F/MF/torque regression.
Optional `retention.xyz` beside it chooses the F/MF preservation subset with
the same full-label contract. Without it, at most 256 evenly spaced train
frames plus all response frames are used; record and inspect the selection.
Caches are rebuilt from the loaded model, including general variable atom
counts and element types. A perturbed-ANN live-autograd parity check is
mandatory. The derivative-cache budget is 2 GiB; choose a smaller explicit
retention set if it is exceeded. No old material-specific cache is loaded.

`refinement.json` records hashes, objective terms, timing, selected frames and
full before/after metrics. `nep_refined_candidate.txt` is always a candidate;
`nep_final.txt` is written only if each E/F/MF/torque RMSE increases by no more
than 1% and unweighted response loss is <=1 and no worse than initially.
An optional validation file is kept out of fitting and must also pass the
ordinary-quantity gate. For contrast refinement, a supplied validation file
must contain complete contrast groups. The report records their initial and
final unweighted response losses, and signing off the model also requires the
final holdout response loss to be at most 1 and no worse than initially.
The numerical gate is not a proof of the correct easy axis, spiral ground state
or extrapolation: inspect physical scans separately.

The initial implementation is single-process/device, float64, and fresh
refinement only. It rejects exact resume, random holdout splitting, scaler
recalibration, and nonempty output folders. `refinement.pt` records final
weights and provenance, not an exact-resume optimizer checkpoint. This is a
TorchNEP interface, not a new GPUMD/SNES input contract.

### Signed contrasts for spin–lattice coupling

Set `spin_response_target contrast` and `lambda_spin_response` in the same
Stage 2 workflow above. A complete group predicts one signed combination
of cell energies (`energy`, eV), Cartesian forces (`force`, eV/Å), or
symmetric pressure tensors (`pressure`, positive in compression, eV/Å³).
The response file needs spins and the corresponding reference observable.
For a two-state force difference, put these fields on the two frame headers:

```text
response_probe=contrast response_group=pair1 response_observable=force response_coefficient=-1 response_scale=0.0003
response_probe=contrast response_group=pair1 response_observable=force response_coefficient=1 response_scale=0.0003
```

The loss averages squared normalized contrast errors over groups. It averages
unprojected vector or tensor errors over components within each group.
To train a signed generalized force, supply the same Cartesian displacement
pattern in the per-atom column `response_mode:R:3` on both frames.
For a pressure projection use a symmetric row-major matrix on every header,
for example `response_tensor="0 0 0 0 0 0.5 0 0.5 0"` selects Cartesian YZ.
The trainer sums atomic virials, symmetrizes, and divides by the frame volume.
Choose one physical residual scale per group in the units of the projected
quantity. Projection vectors and signed coefficients retain their supplied
normalization. Use float64 for small energy or pressure differences.

Supply the finite-angle mapping and sign convention for an effective exchange
or chiral response through the energy coefficients. All frames share species
and atom ordering. Within each fixed geometry the coefficients sum to zero.
To train a change of that response between two lattices, include the two spin
stencils in one group, mark the frames with two distinct `response_geometry`
values, and reverse the sign of one stencil. This cancels independent energy
offsets on each lattice. A derivative also requires the displacement or strain
increment in the coefficients. Angles, axes, cell normalization, reference
quality, and which geometric families to reserve are dataset choices.

For joint training of physically related contrasts, assign a common
`response_profile` to their frames. A `response_profile_kind=curve` groups
scalar observations along one scan, with separate mean and centered variation.
A `vector` profile (default) keeps the physical zero, for example the three
projections of a shear response on the same lattice. Scales and observable
units must agree within a profile; complete profiles stay in one update.
Each profile contributes one mean squared residual. An unprofiled contrast
keeps its previous behavior.

A positive `response_gain_tolerance` (e.g. `0.05`) lets a common positive
rescaling within that fractional band contribute zero training error.
Shape deviations perpendicular to the reference keep their full penalty.
For a centered curve the mean may vary within the same fractional band of
the reference mean. Flat or zero references retain an absolute residual for
spurious variation. Set the tolerance to zero for a matched pointwise
squared-error control with identical grouping. This loss can be used in
the Stage 2 portion of a randomly initialized training run.

Use `response_profile_kind=calibrated` for a signed signal whose confidence
depends on its size. Here `response_scale` is a positive noise floor in the
observable's units. Errors are normalized by the hypotenuse of the reference
and that floor. For a scalar, the Huber penalty (threshold 0.5) starts outside
the specified fractional tolerance of this scale. Multiple values share one
bounded gain in the normalized metric. A squared sign margin targets at least
half the reference magnitude (capped at one minus the tolerance), with weight
twice the squared normalized reference. Exact predictions have zero loss even
below the floor. Set floors from numerical repeatability when available.

Use `response_profile_kind=huber` with zero gain tolerance for a tensor or a
remaining force vector. All components share one RMS reference scale smoothed
by the floor. A force contrast may specify `response_exclude_basis="..."` on
both frames. Supply flattened orthonormal Cartesian rows spanning the modes
already supervised separately. The force residual is then evaluated in the
orthogonal complement. For strain differences keep the reference stencil
inside each signed combination and give both endpoints the same profile.

For a fixed-cell displacement pair, set `response_observable=torque_slope` and
give both frames the same group, species order and spin texture. Set
`response_coordinate` to the signed mode amplitude (−h or +h, Å), and supply
real `mforce` labels in eV/μB. The group fits the central difference of the
site torque spin × mforce on active magnetic sites. Its `response_scale` is
in eV/Å. The coefficients follow from the coordinates. Keep all amplitudes
and modes of a mother structure together when splitting train and validation.

For a relative energy between two phases, set `response_observable=phase_energy`
on both frames of a signed contrast. Use the same species counts and
consistent electronic-structure references. Cells, positions and atom
ordering may differ. Set coefficients `-1/N` and `+1/N` for `N` formula
units per frame, and express `response_scale` in eV per formula unit.
Ordinary `energy` and `force` contrasts still enforce their geometry rules.
