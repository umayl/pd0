**Author:** Oladapo Oyelaja

**Date:** 19 December 2026

# pd0

> *"A new scientific truth does not triumph by convincing its opponents and making them see the light, but rather because its opponents eventually die, and a new generation grows up that is familiar with it."* — Max Planck

`pd0` began with an ordinary, frustrating observation: humans are capable of rigorous logic, yet remain notoriously difficult to persuade even when confronted with direct empirical evidence. Rather than dismissing that resistance as a defect, I found myself returning to a simpler paradox: *how can a rational mind refuse rational evidence—and remain rational precisely because of that refusal?*

Most learning systems treat memory as an open field of weights updated globally—where every new observation immediately alters what was already established. Yet a mind that surrenders unconditionally to every incoming signal cannot distinguish a shift in reality from passing noise; without structural boundaries, responsiveness collapses into amnesia. When you strip the problem down to the fewest physical rules needed to preserve structure under strict local conservation, that paradox resolves itself. If confirmed peaks are forced to isolate themselves behind empty `0` boundaries, inertial resistance ceases to be a flaw. As it turns out, stubbornness is what prevents a rational system from believing anything and everything all at once.

What follows is the resulting primitive: `PD0Lattice` (**Perception / Determination / Zero-Moats**), a deterministic, integer-conserving 2D lattice that learns continuously in ~4 KB of memory without backpropagation or fitted hyperparameters.

## I. Quick start

`pd0` is a Rust library for streams of scalar observations. Use `Forecaster` when the observations are in their original units, or `PD0Lattice` when you already have normalized inputs. The crate uses only the Rust standard library, including in its tests; Python is only needed to rerun the reference.

```sh
cargo add --git https://github.com/umayl/pd0 --tag v0.2.1 pd0
```

```rust
use pd0::Forecaster;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut model = Forecaster::new(16, true)?;
    for x in [42.0, 64.0, 43.0] {
        let forecast = model.observe(x, true)?;
        println!("{:?}", forecast.pred);
    }
    println!("next prediction: {:?}", model.forecast()?);
    Ok(())
}
```

### I.A. Prediction and observation

`forecast()` reads the current state without changing it. `observe(x, check)` returns the forecast that was available **before** `x` arrived, then updates the model with `x`. The first observation warms up the bounds and has no prior forecast.

```text
read the lattice and the previous bounds
    pred = low + u_hat * (high - low), or None if no bounds exist
extend the bounds to include x
    u = (x - low) / (high - low) using the updated bounds
    u = 0.5 if the bounds coincide
advance the lattice using u and the pre-observation u_hat
```

In the example, observing `42.0` establishes both bounds at `42.0`. The prediction for the second observation is therefore `42.0`, not `64.0`. Only after that prediction is made does `64.0` extend the upper bound. This separation is what allows each prediction to be scored without seeing the value it predicts.

* **`pred`** is the prediction in the original input units. **`r_pred`** is the receptivity-only prediction from the same pre-observation state. Both are `None` on the first observation.
* **`u_hat`** is the pre-observation prediction in lattice coordinates. **`u`** is the new observation in those coordinates, after updating the bounds.
* **`use_d`** selects the readout used for forecasting and feedback. Running a separate `Forecaster` with `use_d = false` is not the same experiment as reading `r_pred` from a run with `use_d = true`: a different forecast can change the next update.

For already normalized inputs, `PD0Lattice::step_event(u, u_hat, check)` accepts `u` and an optional prediction on `[0, 1]`. Use `check = true` to check invariants during updates. For a finite slice of raw observations, `run_pd0` returns the sequence of predictions and the final lattice. The public API is in [src/lib.rs](src/lib.rs).

### I.B. Preview without committing an observation

`peek(x, check)` simulates the same event as `observe(x, check)`, but on a clone. It returns an `Observation` with the same prediction and normalized input, plus the simulated settle count `k`, the change in cell-held mass (`energy_delta`), the change in reservoir mass (`reservoir_delta`), and two pre-event flags:

* **`anchor_hit`** is true if the input's highest-stimulus column contains an existing anchor.
* **`moat_hit`** is true if any cell in that column is currently defended by an existing anchor. The check uses this input's stimulus and the lattice's pre-event `unlocked` state.

The hit flags are independent and can both be true. The mass changes satisfy `energy_delta + reservoir_delta == Q` for a successful event. The original forecaster's bounds and lattice remain unchanged. This preview clones the lattice and performs a full simulated event, so it is intended for inspection or decision-making, not as a cheaper alternative to `observe`.

```rust
let preview = model.peek(70.0, true)?;
println!(
    "prediction={:?}, settle={}, anchor={}, moat={}",
    preview.pred, preview.k, preview.anchor_hit, preview.moat_hit
);
let actual = model.observe(70.0, true)?;
assert_eq!(preview, actual);
```

`Forecast` remains as a type alias for `Observation`, so existing code that names the return type `Forecast` can keep doing so.

## II. Mechanism

### II.A. Geometry and state

The lattice has `N × N` cells and one input coordinate, not two. A cell in column `c` has coordinate `μ = c / (N − 1)`; every row in that column receives the same raw stimulus. Mass moves through orthogonal neighbors only. Cell order is row-major, and each cell's neighbors are visited in up, down, left, right order, omitting out-of-bounds entries.

| State | Role |
|---|---|
| `D` | Integer mass per cell, from zero to capacity `Q`. Initially zero. |
| `R` | Receptivity per cell. Initially uniform at `1 / (N × N)`. |
| `A` | Anchor flags. An anchor is a full cell in the settled state. No two anchors share an edge. |
| `Pi`, `unlocked` | Competitive pressure and the unlock flag; both reset when an anchor is demoted. |
| `S` | This event's stimulus, computed from the distance between `u` and each cell's coordinate. |
| `reservoir` | Mass not currently held in cells. It remains in the system and can be offered again. |

### II.B. One event

```text
stimulus: S[i] = exp(-(u - μ[i])² / (2 * σ²))
inject
erode
settle:
    siphon
    admit
    repeat until neither moves mass
curiosity
```

* **Inject:** The stimulus is first apportioned into `Q` integer shares for measuring pressure. Each still-locked anchor blocks injection into its orthogonal neighbors and compares its own share with the strongest neighboring share from a different column. Stronger neighboring evidence builds pressure; matching evidence can discharge it back toward zero. Vertical neighbors are part of the moat but do not compete for pressure because they share the anchor's input coordinate.
* **Route the new mass:** The injection weights combine existing mass, receptivity, and the stimulus. With `x = D[i] / Q`, the incident weight is `(x + ε * R[i])^γ * S[i]`. Still-locked anchors use that full weight; other cells multiply it by `1 - x * x`. The largest-remainder allocation gives out integer quanta, breaking ties by input order. The eligible non-anchor with the highest positive weight can receive a separate bonus of `floor(reservoir * |u - u_hat|)`. Blocked or over-capacity offers go to the reservoir.
* **Erode:** Pressure at or above the anchor's mass unlocks it. Only the excess above its mass erodes it, up to the amount it holds; the eroded mass returns to the reservoir. An unlocked anchor stops defending a neighbor only if that neighbor has a strictly stronger stimulus.
* **Settle:** `siphon` reads a snapshot of mass and routes quanta from weaker cells toward eligible stronger neighbors. A defending anchor can drain a weaker non-anchor neighbor completely. `admit` demotes anchors below capacity, admits full cells with no adjacent anchor, then drains any remaining mass from defended moats. Admission proceeds in cell order, so an earlier admission can prevent a later neighboring cell from becoming an anchor.
* **Curiosity:** Update `R` from the previous `R` values after mass has settled. An anchor keeps `kept = R[i] * S[i]`, then refreshes to `kept + S[i] * (1 - kept)`. A non-anchor combines decay, a local term proportional to `S[i] * D[i] / Q`, and the mean of its neighbors' previous receptivities. This phase changes receptivity, not mass.

The settled checks require full anchors and empty defended moats. The mass balance holds after each phase:

```text
sum(D) + reservoir == injected == Q * events
```

Only injection adds new mass. The other transfers move existing quanta between cells and the reservoir. In particular, surprise changes where mass is offered, not how much enters the system. The settle counters record the number of passes in the latest event and across all events without storing the event history.

### II.C. Reading the lattice

The normalized prediction is the weighted mean of the supported cells' coordinates: `fsum(weight[i] * μ[i]) / fsum(weight[i])`. With structural readout enabled and nonzero mass present, only cells with mass enter that mean, weighted by `D[i] * (R[i] / scale)²`. Otherwise all cells enter, weighted by `(R[i] / scale)²`. The scale is the maximum receptivity on the support. Dividing by it before squaring avoids squaring tiny receptivities directly; the common factor cancels in the mean.

## III. Constants

These are *prescribed structural constants*, not fitted values.

| Constant | Value | Role |
|---|---:|---|
| `Q` | `2^30` | Cell capacity and new quanta injected per event. |
| `BETA_C` (`β`) | `0.122` | Receptivity decay and neighbor coupling for non-anchors. |
| `GAMMA` (`γ`) | `2` | Exponent on the incident injection weight's mass-and-receptivity term. |
| `EPS` (`ε`) | `0.05` | Scales receptivity in that term, so a cell with no mass can still receive an offer. |
| `SIGMA_S` (`σ`) | `1/16` | Stimulus width in normalized coordinates. It does not grow or shrink with the grid. |

## IV. Verified results (Rust)

The behavioral and benchmark values below were measured with `cargo test --release -- --nocapture` on `x86_64-pc-windows-msvc`, rustc 1.99.1, at `pd0 v0.1.0` (`9fe92cddba7af24c8569afec4457e63b6393470b`). Rust values are printed next to the frozen Python reference values. The `peek` API added in v0.2.0 is validated separately by the release test suite. The v0.2.1 speedups (shared stimulus and readout work, a cached next prediction, selection instead of sorting in allocation, and an exactness-checked compensated sum ahead of `fsum`) are bit-exact: every frozen value below is unchanged.

### IV.A. Behavioral suites

**Adjacent reversal.** The probes start with a confirmed anchor, then apply sustained evidence from its neighboring column. The noise control jitters the stimulus around the anchor's own coordinate. Unlock and demotion are separate observations: a probe records unlock just after erosion because admission can clear the flag later in the same event.

| Reversal check | 16×16 Rust (Python reference) | 32×32 Rust (Python reference) |
|---|---|---|
| Single adjacent shift: first unlock / first demotion / demotions | 87 / 87 / 3 (same) | None / none / 0 (same) |
| Single adjacent shift: first takeover / final old anchor / final target anchor | None / true / false (same) | None / true / false (same) |
| Single noise / match / far controls | No unlock, demotion, or takeover; old/target anchors true/false (same) | No unlock, demotion, or takeover; old/target anchors true/false (same) |
| Adjacent shifts, 50 seeds: unlocked / demoted | 50/50 / 50/50 (same) | 0/50 / 0/50 (same) |
| Median event of first unlock / first demotion | 87 / 87 (same) | None / none (same) |
| Adjacent shifts: total demotions / ever took over / final takeover | 154 / 0 / 0 (same) | 0 / 0 / 0 (same) |
| Noise controls, 50 seeds: unlocked / demoted / total demotions | 0 / 0 / 0 (same) | 0 / 0 / 0 (same) |

**Return to A.** The A→B→A probes train at A, shift to B, then present A again. One-step recall means the next normalized forecast lands in A's original column after one return cue. It does not mean an exact numerical match to A. Retaining an anchor and immediately forecasting its column are separate outcomes.

| Fixed trace, A = 0.2 and B = 0.8 | 16×16 Rust (Python reference) | 32×32 Rust (Python reference) |
|---|---|---|
| A anchors: original / surviving / refreshed / retained | 7 / 7 / 7 / 7 (same) | 15 / 15 / 15 / 15 (same) |
| B predicted before return / B anchors / B retained | Yes / 4 / 4 (same) | Yes / 15 / 15 (same) |
| Forecast before first A cue | 0.7978922164218032 (same) | 0.8042581069380382 (same) |
| Forecast after first A cue | 0.20292844385979478 (same) | 0.19686082868506885 (same) |
| Error after first cue, in columns | 0.04392665789692174 (same) | 0.10268568923713417 (same) |
| Gap in columns / cues to first hit | 9 / 1 (same) | 19 / 1 (same) |

| Return trials, 50 seeds | 16×16 Rust (Python reference) | 32×32 Rust (Python reference) |
|---|---|---|
| Acquired A and acquired B | 50 each (same) | 50 each (same) |
| Original A anchors retained and refreshed / both sets fully retained | 49 / 48 (same) | 50 / 50 (same) |
| Predicted B before cue and A after first cue | 49/50 (same) | 20/50 (same) |
| Next forecast in A column after first cue | **50/50** (same) | **20/50** (same) |
| Eventually hit A column / median cues among hits | 50 / 1 (same) | 49 / 7 (same) |
| First-cue forecast within one column | 50/50 (same) | 43/50 (same) |
| First-cue hits by gap | 1–4 columns: 20/20; 5–15: 30/30 (same) | 1–8 columns: 0/17; 9–31: 20/33 (same) |

**Clean shift.** For a shift from 0.2 to 0.8, the lag is the number of events until the target column first gains an anchor. After warm-ups of 20, 64, and 128 events, the Rust lags were 1, 2, and 10 events at 16×16, and 1, 1, and 2 at 32×32. Both sequences match the Python reference.

### IV.B. Benchmark, mean RMSE ± standard error

The benchmark uses 50 seeded synthetic streams whose underlying level changes at irregular intervals, with noise added to each observation. Each run scores 199 one-step predictions after a single warm-up observation. The table reports mean per-seed RMSE and its standard error; lower is better.

* **Same states:** Read the same lattice without `D` in the output weights, while leaving its usual `D·R²` feedback in place. This isolates the readout's use of stored mass.
* **Own feedback:** Run a separate lattice whose receptivity-only prediction also determines surprise. Its update path can diverge from the full model.
* **RW:** Compare with a Rescorla–Wagner baseline that moves a fixed fraction `α` of the way from its previous estimate toward the observation at each step.

| Model | 16×16 Rust | 16×16 Python | 32×32 Rust | 32×32 Python |
|---|---:|---:|---:|---:|
| D·R² (PD0) | 23.36 ± 0.64 | 23.36 ± 0.64 | 26.20 ± 0.90 | 26.20 ± 0.90 |
| R² only, same states | 24.79 ± 0.79 | 24.79 ± 0.79 | 30.03 ± 1.21 | 30.03 ± 1.21 |
| R² only, own feedback (`use_d = false`) | 24.69 ± 0.80 | 24.69 ± 0.80 | 29.89 ± 1.19 | 29.89 ± 1.19 |
| RW α = .25 | 27.51 ± 0.91 | 27.51 ± 0.91 | 27.51 ± 0.91 | 27.51 ± 0.91 |
| RW α = .65 | 22.60 ± 0.65 | 22.60 ± 0.65 | 22.60 ± 0.65 | 22.60 ± 0.65 |

| Paired difference (positive means D·R² is better) | 16×16 Rust (Python) | 32×32 Rust (Python) |
|---|---|---|
| R², same states − D | +1.436, 95% CI [+0.828, +2.044], D wins 34/50 (same) | +3.837, 95% CI [+2.638, +5.037], D wins 42/50 (same) |
| R², own feedback − D | +1.329, 95% CI [+0.741, +1.917], D wins 35/50 (same) | +3.695, 95% CI [+2.497, +4.893], D wins 42/50 (same) |
| RW .65 − D | −0.761, 95% CI [−1.071, −0.451], D wins 14/50 (same) | −3.600, 95% CI [−4.380, −2.820], D wins 0/50 (same) |
| Changes / two-event windows / initially unanchored columns / event 1 / event 2 only | 498 / 476 / 121 / 21 / 10 (same) | 498 / 476 / 283 / 23 / 8 (same) |

The differences are computed per seed, then averaged. Mass weighting improves the readout relative to both receptivity-only comparisons on this benchmark, but the faster RW baseline has lower mean error at both sizes. The column counters answer a different question: among changes with two observations in the new regime, how often does the column of the *first* observation gain an anchor by event one or two, if it had none before the change? The second observation does not redefine the column being tracked.

## V. Memory footprint

Measured by `state_bytes()`:

| Side N | Learned (D + R) | Persistent state | Transient S | Geometry |
|---:|---:|---:|---:|---:|
| 16 | 4,096 B | 6,684 B | 2,048 B | 9,728 B |
| 32 | 16,384 B | 26,652 B | 8,192 B | 39,936 B |

The approximately 4 KB figure for 16×16 refers to the learned `D` and `R` arrays only. The persistent figure already includes those arrays, plus `Pi`, anchors, `unlocked`, the reservoir, and counters. The transient figure counts the stored stimulus, which is recomputed each event. Geometry counts coordinates and neighbor indices, which are derivable from `N`. These are logical state sizes, not peak memory or allocator accounting: temporary work arrays, unused capacity, and allocation overhead are not included.

`injected` is an `i64` and overflows after about 8.6 × 10⁹ events; with release overflow checks enabled, that overflow panics.

## VI. Known limitations

- Injection reads `unlocked` values written by the previous event's erosion, so unlock takes effect one event later.
- An anchor at the exact `Pi == D` threshold unlocks with zero erosion. While unlocked it skips pressure updates and can remain unlocked until demoted.
- The anchor cap is checked as `count(A) <= (cells + 1) / 2` in `check` and `count(A) <= N*N / 2` in stream checks; these bounds agree for the tested even-sized grids.
- At 32×32, adjacent shifts did not unlock an anchor in 300 events in any of 50 seeds. Neighbor spacing `1/31` is below `σ = 1/16`, making pressure gain per event small.
- Old anchors are retained. The 3,000-event sweeps reached 111/128 max anchors (256 cells) at 16×16 and 457/512 max anchors (1,024 cells) at 32×32.
- Fast Rescorla–Wagner (`α = .65`) has lower RMSE than PD0 at both benchmark sizes. PD0 does improve over its own `use_d = false` ablation.
- One-step A→B→A recall was 50/50 at 16×16 and 20/50 at 32×32.
- The surprise bonus can exceed an individual cell's capacity; overflow is returned to the reservoir during the same event.
- `step_event` defaults `u_hat` to `readout(true)`, even when a caller otherwise uses `use_d = false`.

## VII. Reproducing the reference

Run the Rust suite with `cargo test --release -- --nocapture` to see the measured and expected values. The [invariant suite](tests/invariants.rs) checks conservation, anchor/moat rules, replay of the same stream, and that perturbing an observation cannot change any prediction already made before that value was seen. It also checks the locked README prefix and the exact bytes of all five [reference files](reference/).

The reference target is `x86_64-pc-windows-msvc`. On other targets the suite still enforces structural invariants, but reports differences from platform-dependent goldens instead of treating them as invariant failures. The bitwise results depend on the platform math library; even Windows runtime updates or a different CPU math path can affect those comparisons.

To rerun the Python behavioral suite, benchmark, and fixture generator, use CPython 3.11.x. The frozen values came from 3.11.4. Python 3.12 changed how the built-in `sum()` adds floats, which can change how quanta are allocated and therefore the trajectory. Do not run the assertion suite with `-O`.

```sh
cd reference
python -B pd0_ref_tests.py
python -B pd0_benchmark.py
python -B make_goldens.py
```
