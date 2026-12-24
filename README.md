**Author:** Oladapo Oyelaja  
**Date:** 19 December 2026

# pd0

> *"A new scientific truth does not triumph by convincing its opponents and making them see the light, but rather because its opponents eventually die, and a new generation grows up that is familiar with it."* — Max Planck

`pd0` began with an ordinary, frustrating observation: humans are capable of rigorous logic, yet remain notoriously difficult to persuade even when confronted with direct empirical evidence. Rather than dismissing that resistance as a defect, I found myself returning to a simpler paradox: *how can a rational mind refuse rational evidence—and remain rational precisely because of that refusal?*

Most learning systems treat memory as an open field of weights updated globally—where every new observation immediately alters what was already established. Yet a mind that surrenders unconditionally to every incoming signal cannot distinguish a shift in reality from passing noise; without structural boundaries, responsiveness collapses into amnesia. When you strip the problem down to the fewest physical rules needed to preserve structure under strict local conservation, that paradox resolves itself. If confirmed peaks are forced to isolate themselves behind empty `0` boundaries, inertial resistance ceases to be a flaw. As it turns out, stubbornness is what prevents a rational system from believing anything and everything all at once.

What follows is the resulting primitive: `PD0Lattice` (**Perception / Determination / Zero-Moats**), a deterministic, integer-conserving 2D lattice that learns continuously in ~4 KB of memory without backpropagation or fitted hyperparameters.

**What the 4 KB measures.** At 16×16, mass `D` and receptivity `R` together occupy
**4,096 bytes**. That is the learned state, not the whole allocation. A new lattice
requested 21,000 heap bytes plus 256 inline bytes on the measured 64-bit build
([accounting](#v-memory-footprint)).

The question this implementation tests is narrower than the analogy above: can a
stream retain a peak through noise and still move it when the evidence persists?

- **Memory.** Each observation adds `Q` integer quanta. Mass in the cells plus the
  reservoir must equal all mass injected so far. A locked anchor keeps its edge
  neighbors empty. Repeated pressure can unlock it.
- **Refusal has a cost.** In the [50-seed controls](#iva-behavioral-suites), noise
  caused no demotions. At 32×32, none of the adjacent shifts unlocked the old anchor
  either. Both simpler delta-rule baselines beat the lattice on the piecewise-constant
  forecasting benchmark.
- **Composition.** [`epi`](https://github.com/umayl/epi) puts a lattice on each
  signal and pairwise gap. Its trust decision emerges from comparing those forecasts;
  `pd0` itself knows nothing about channels, objects or actions.

## I. Quick start

`pd0` is a Rust library for streams of scalar observations. Use `Forecaster` when the observations are in their original units, or `PD0Lattice` when you already have normalized inputs. The crate uses only the Rust standard library, including in its tests; Python is only needed to rerun the reference.

```sh
cargo add --git https://github.com/umayl/pd0 --tag v0.4.0 pd0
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

For a bank of structural forecasts, `normalize(x, bounds)` returns `(u, updated_bounds)`. Start each stream with `bounds = None` and `u_hat = lattice.readout(true)?`. `lattice.observe_scalar(u, u_hat, check, &mut scratch)?` steps the same event and returns **the next normalized prediction**. Keep that prediction and the updated bounds per stream. A `PD0Scratch::default()` can be reused across streams; it holds no learned state. This path omits the second readout and hit/energy diagnostics, not mass weighting or anchor dynamics. The settle count remains available via `last_settle()`.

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
* **Curiosity:** Update `R` from the previous `R` values after mass has settled. An anchor keeps `kept = R[i] * S[i]`, then refreshes to `max(kept + S[i] * (1 - kept), (1 - β) * R[i])`: a stimulated anchor is refreshed, and an unstimulated one loses at most a fraction `β` of its receptivity per event instead of collapsing toward zero. A non-anchor combines decay, a local term proportional to `S[i] * D[i] / Q`, and the mean of its neighbors' previous receptivities. This phase changes receptivity, not mass.

The settled checks require full anchors and empty defended moats. The mass balance holds after each phase:

```text
sum(D) + reservoir == injected == Q * events
```

Only injection adds new mass. The other transfers move existing quanta between cells and the reservoir. In particular, surprise changes where mass is offered, not how much enters the system. The settle counters record the number of passes in the latest event and across all events without storing the event history. See the [formal proofs](#vii-formal-proofs) for why the balance holds and why settling ends.

### II.C. Reading the lattice

The normalized prediction is the weighted mean of the supported cells' coordinates: `fsum(weight[i] * μ[i]) / fsum(weight[i])`. With structural readout enabled and nonzero mass present, only cells with mass enter that mean, weighted by `D[i] * (R[i] / scale)²`. Otherwise all cells enter, weighted by `(R[i] / scale)²`. The scale is the maximum receptivity on the support. Dividing by it before squaring avoids squaring tiny receptivities directly; the common factor cancels in the mean.

## III. Constants

These are fixed model choices, not values fitted during observation. The caller
also chooses the side length and readout. There are no neural weights, gradient
updates or pretrained model files.

| Constant | Value | Role |
|---|---:|---|
| `Q` | `2^30` | Cell capacity and new quanta injected per event. |
| `BETA_C` (`β`) | `0.122` | Receptivity decay and neighbor coupling for non-anchors; the largest fraction of receptivity an anchor can lose in one event. |
| `GAMMA` (`γ`) | `2` | Exponent on the incident injection weight's mass-and-receptivity term. |
| `EPS` (`ε`) | `0.05` | Scales receptivity in that term, so a cell with no mass can still receive an offer. |
| `SIGMA_S` (`σ`) | `1/16` | Stimulus width in normalized coordinates. It does not grow or shrink with the grid. |

## IV. Verified results (Rust)

The behavioral and benchmark values below were measured with `cargo test --release -- --nocapture` on `x86_64-pc-windows-msvc`, rustc 1.99.1, at `pd0 v0.3.0`. Rust values are printed next to the Python reference values, which were regenerated with the v0.3.0 rule and match bit for bit. The `peek` API added in v0.2.0 is validated separately by the release test suite.

**What changed in v0.4.0.** No value below. v0.4.0 adds `PD0Scratch`, `observe_scalar` and `normalize` for banks of structural forecasts, and moves settling scratch out of each lattice so many lattices can share it. The Python reference still matches bit for bit.

**What changed in v0.3.0.** Two changes alter results; the rest are bit-exact speedups.

* **Anchor receptivity decays instead of resetting.** Through v0.2.1 an anchor's receptivity was replaced by `kept + S(1 - kept)` on every event. An anchor far from the current input has `S ≈ 0`, so its receptivity collapsed toward zero in a single event, the readout weight moved almost entirely onto the column of the latest input, and the forecast was close to persistence: it repeated the last observation. The v0.2.1 one-cue A→B→A recall of 50/50 at 16×16 was that persistence, not retrieval from memory. With the floor `(1 - β) R`, retained anchors keep contributing to the readout, so the forecast integrates evidence across events and resists a single contrary cue.
* **Squares are computed as `x * x`.** The squares in the stimulus and the readout, and the `γ = 2` power in injection, previously went through `powf` (`**` in Python), which differs from `x * x` in the last bit for about 1 in 2,000 inputs. The reference now uses `x * x` as well.
* **Bit-exact speedups:** neighbor lists stored as one flat array, an allocation-free siphon with rank-based remainder allocation for up to four recipients, and integer-key selection in the floating-point allocation. These do not change any value.

The cost of the first change is stated plainly in IV.B and VI: on the piecewise-constant benchmark, persistence was the better forecaster, so PD0's RMSE rose and both Rescorla–Wagner baselines now beat it. In exchange, mass weighting now beats both receptivity-only ablations on 50/50 seeds at 16×16, and downstream consumers that score channels by forecast error (such as `epi`) see a forecast that actually depends on what the lattice has learned. Values for v0.2.1 remain available at that tag.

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

**Return to A.** The A→B→A probes train at A, shift to B, then present A again. One-step recall means the next normalized forecast lands in A's original column after one return cue. It does not mean an exact numerical match to A. Retaining an anchor and immediately forecasting its column are separate outcomes: since v0.3.0 the A anchors are retained, but the forecast weighs them against the retained B anchors and needs several A cues to cross back.

| Fixed trace, A = 0.2 and B = 0.8 | 16×16 Rust (Python reference) | 32×32 Rust (Python reference) |
|---|---|---|
| A anchors: original / surviving / refreshed / retained | 7 / 7 / 7 / 7 (same) | 15 / 15 / 15 / 15 (same) |
| B predicted before return / B anchors / B retained | Yes / 7 / 7 (same) | Yes / 15 / 15 (same) |
| Forecast before first A cue | 0.7993074768440124 (same) | 0.8042853194127838 (same) |
| Forecast after first A cue | 0.5445074142291818 (same) | 0.49739752217439365 (same) |
| Error after first cue, in columns | 5.167611213437727 (same) | 9.419323187406203 (same) |
| Gap in columns / cues to first hit | 9 / 12 (same) | 19 / 15 (same) |

| Return trials, 50 seeds | 16×16 Rust (Python reference) | 32×32 Rust (Python reference) |
|---|---|---|
| Acquired A and acquired B | 50 each (same) | 50 each (same) |
| Original A anchors retained and refreshed / both sets fully retained | 49 / 48 (same) | 50 / 50 (same) |
| Predicted B before cue and A after first cue | 0/50 (same) | 0/43 (same) |
| Next forecast in A column after first cue | 1/50 (same) | 0/50 (same) |
| Eventually hit A column / median cues among hits | 50 / 9 (same) | 47 / 16 (same) |
| First-cue forecast within one column | 8/50 (same) | 1/50 (same) |
| First-cue hits by gap | 1–4 columns: 1/20; 5–15: 0/30 (same) | 1–8 columns: 0/17; 9–31: 0/33 (same) |

**Clean shift.** For a shift from 0.2 to 0.8, the lag is the number of events until the target column first gains an anchor. After warm-ups of 20, 64, and 128 events, the Rust lags were 1, 2, and 10 events at 16×16, and 1, 1, and 2 at 32×32. Both sequences match the Python reference.

### IV.B. Benchmark, mean RMSE ± standard error

The benchmark uses 50 seeded synthetic streams whose underlying level changes at irregular intervals, with noise added to each observation. Each run scores 199 one-step predictions after a single warm-up observation. The table reports mean per-seed RMSE and its standard error; lower is better.

* **Same states:** Read the same lattice without `D` in the output weights, while leaving its usual `D·R²` feedback in place. This isolates the readout's use of stored mass.
* **Own feedback:** Run a separate lattice whose receptivity-only prediction also determines surprise. Its update path can diverge from the full model.
* **RW:** Compare with a Rescorla–Wagner baseline that moves a fixed fraction `α` of the way from its previous estimate toward the observation at each step.

| Model | 16×16 Rust | 16×16 Python | 32×32 Rust | 32×32 Python |
|---|---:|---:|---:|---:|
| D·R² (PD0) | 28.55 ± 1.05 | 28.55 ± 1.05 | 33.90 ± 1.41 | 33.90 ± 1.41 |
| R² only, same states | 29.86 ± 1.12 | 29.86 ± 1.12 | 34.93 ± 1.45 | 34.93 ± 1.45 |
| R² only, own feedback (`use_d = false`) | 29.82 ± 1.11 | 29.82 ± 1.11 | 34.91 ± 1.44 | 34.91 ± 1.44 |
| RW α = .25 | 27.51 ± 0.91 | 27.51 ± 0.91 | 27.51 ± 0.91 | 27.51 ± 0.91 |
| RW α = .65 | 22.60 ± 0.65 | 22.60 ± 0.65 | 22.60 ± 0.65 | 22.60 ± 0.65 |

| Paired difference (positive means D·R² is better) | 16×16 Rust (Python) | 32×32 Rust (Python) |
|---|---|---|
| R², same states − D | +1.316, 95% CI [+1.142, +1.491], D wins 50/50 (same) | +1.033, 95% CI [+0.874, +1.193], D wins 50/50 (same) |
| R², own feedback − D | +1.268, 95% CI [+1.080, +1.456], D wins 50/50 (same) | +1.009, 95% CI [+0.756, +1.262], D wins 46/50 (same) |
| RW .65 − D | −5.952, 95% CI [−7.047, −4.856], D wins 2/50 (same) | −11.301, 95% CI [−13.132, −9.469], D wins 0/50 (same) |
| Changes / two-event windows / initially unanchored columns / event 1 / event 2 only | 498 / 476 / 116 / 24 / 8 (same) | 498 / 476 / 280 / 20 / 11 (same) |

The differences are computed per seed, then averaged. Mass weighting improves the readout relative to both receptivity-only comparisons on this benchmark, but both RW baselines have lower mean error at both sizes. The level in these streams jumps at irregular intervals and then stays put, which rewards repeating the last observation; PD0 deliberately does not do that (see IV, "What changed in v0.3.0"). The column counters answer a different question: among changes with two observations in the new regime, how often does the column of the *first* observation gain an anchor by event one or two, if it had none before the change? The second observation does not redefine the column being tracked.

## V. Memory footprint

Measured by `state_bytes()`:

| Side N | Learned (D + R) | Persistent state | Transient S | Geometry |
|---:|---:|---:|---:|---:|
| 16 | 4,096 B | 6,684 B | 2,048 B | 9,728 B |
| 32 | 16,384 B | 26,652 B | 8,192 B | 39,936 B |

Persistent includes `D` and `R`, pressure, anchors, `unlocked`, the reservoir and
counters. Transient counts the stored stimulus. Geometry counts coordinates and
used neighbor indices, not the row offsets or spare capacity.

For a separate allocation check, a counting wrapper around Rust's system allocator
measured live requested bytes immediately before and after `PD0Lattice::new`.
`size_of_val` measured the inline struct. These are **alternative** counts, not
bytes to add to the table above.

| Side | Live heap | Inline | Total |
|---:|---:|---:|---:|
| 16 | 21,000 B | 256 B | 21,256 B |
| 32 | 83,976 B | 256 B | 84,232 B |

Measured on 64-bit Windows, Rust 1.99.1, revision `4675be0`. Excludes allocator
metadata, scratch space and process overhead. `PD0Scratch::with_capacity(N*N)`
now reserves the transfer buffers, a settling mask, injection weights, ranking
keys and blocking flags. On a 64-bit target that is `41*N*N + 8*ceil(N*N/64)`
bytes of buffer capacity: 10,528 B at 16×16 and 42,112 B at 32×32, up from
4,096 B and 16,384 B for the two transfer buffers alone. This is a **per-worker**
cost when using `observe_scalar`: a sequential caller can share one scratch
across lattices. `Forecaster::observe` uses temporary scratch for each call.

`injected` is an `i64` and overflows after about 8.6 × 10⁹ events; with release overflow checks enabled, that overflow panics.

### V.A. Speed

**Benchmark CPU: Intel Core i5-8400T** (6 cores, 6 threads, 1.70 GHz base).
The first table uses one thread. The second measures independent streams
on all six cores of the same machine.

**Same inputs, different histories.** Start a fresh lattice for
each of the 50 benchmark streams, or carry one lattice and its running bounds
through all 10,000 observations. At 32×32 the first workload takes 33,313 settle
passes, the second 11,214. The counts are identical before and after optimization.
The difference in timing comes from the work per pass and per event, not an
earlier stopping rule.

Median **ns/event**, `e4b5c9e` → optimized, with the throughput ratio in
parentheses. Lower times are better. Both paths use structural prediction and
`check = false`; scalar includes normalization and reuses `PD0Scratch`, while
`observe` also computes the second forecast and diagnostics.

| Side | Stream | `observe_scalar` | `Forecaster::observe` |
|---:|:---|---:|---:|
| 4 | 50 × 200 | 2,706 → 1,294 (2.09×) | 3,208 → 1,907 (1.68×) |
| 4 | 1 × 10,000 | 2,493 → 1,168 (2.13×) | 2,966 → 1,808 (1.64×) |
| 8 | 50 × 200 | 6,835 → 4,022 (1.70×) | 7,863 → 5,104 (1.54×) |
| 8 | 1 × 10,000 | 6,083 → 3,439 (1.77×) | 7,090 → 4,402 (1.61×) |
| 16 | 50 × 200 | 27,593 → 19,923 (1.38×) | 30,818 → 22,625 (1.36×) |
| 16 | 1 × 10,000 | 18,746 → 11,584 (1.62×) | 21,485 → 14,016 (1.53×) |
| 32 | 50 × 200 | 141,291 → 115,059 (1.23×) | 149,181 → 126,218 (1.18×) |
| 32 | 1 × 10,000 | 69,062 → 48,848 (1.41×) | 80,609 → 53,826 (1.50×) |

Run the [timing test](tests/invariants.rs) with:

```text
cargo test --release --test invariants event_throughput -- --ignored --nocapture
```

Each entry is the median of five run means, alternating which build ran first.
Both builds used the same timing test, `changepoint_env` seeds 100–149, one
thread, rustc 1.99.1 on `x86_64-pc-windows-msvc`. Timing
includes model initialization, not stream generation or scalar scratch reservation.
These are throughput measurements, not bounds on a single event's latency.

**Many lattices at once.** One event is a chain of dependent phases (inject,
erode, settle until quiet, read out) that takes about 1–110 µs here, too short
to split across threads, and pd0 has no dependencies to supply a thread pool.
Parallelism belongs one level up. `PD0Lattice`, `PD0Scratch` and `Forecaster`
are `Send + Sync`, lattices share no state, and each worker keeps its own
scratch. A [test](tests/invariants.rs) runs the 50 benchmark streams on worker
threads and checks every forecast, settle count and final state against the
serial run bit for bit.

Same 50 × 200 `observe_scalar` workload, one lattice per stream, streams pulled
from a shared counter by six worker threads. Median of five runs:

| Side | 1 thread, ns/event | 6 threads, ns/event | Throughput |
|---:|---:|---:|---:|
| 4 | 1,301 | 437 | 2.97× |
| 8 | 4,253 | 1,044 | 4.07× |
| 16 | 19,954 | 4,041 | 4.94× |
| 32 | 112,472 | 23,845 | 4.72× |

```text
cargo test --release --test invariants parallel_event_throughput -- --ignored --nocapture
```

Each stream reserves its own scratch. Small lattices scale less: a 4×4 stream
finishes in about a quarter of a millisecond, so thread start-up and memory
traffic take a larger share.

### V.B. What the lattice can skip

**An empty cell cannot receive from a weaker one.** A full anchor cannot
donate, accept more mass or lose its status during settling. Those two facts
let the [settling loop](src/lib.rs) rule out work for the entire event after
erosion. An anchor eroded all the way to zero is still a candidate: admission
has to demote it.

Mass, pressure, receptivity and flags already occupy separate contiguous arrays
(structure of arrays). The loop now packs the candidates into one bit per cell.
Counting trailing zeros locates the next cell; `bits &= bits - 1` removes it
from the scan. Visiting low bits first preserves the original admission order.
Full anchors still participate as neighbors. Their incoming shares go straight
to the reservoir. Other transfers accumulate separately, so the mass array
itself serves as the snapshot without a copy on every pass.

Two other places exploit repetition without changing floating-point arithmetic:

- **Pressure.** The stimulus repeats down each column. Sum the whole grid in
  the original order, but divide and rank only one row. If several columns tie
  at the last fractional share, award the remaining quanta across those
  columns in row-major order. Simply copying one row of rounded shares would
  break conservation.
- **Readout.** Compute each supported weight once and feed two independent
  compensated sums, one for `weight * μ` and one for `weight`. Each retains
  its own rounding check and exact `fsum` fallback. No support-index, square
  or weight vectors are needed for prediction.

### V.C. Earlier measurements

Historical measurements, not a current latency guarantee: mean time per
`Forecaster::observe(x, false)` with `use_d = true`, over 20,000 events of a noisy
two-sine stream (best of three runs), and the time to clone the lattice, as `peek`
does. Intel Core i5-8400T, rustc 1.99.1, `--release`, single thread.

| Side N | v0.2.1 observe | v0.3.0 observe | v0.2.1 clone | v0.3.0 clone |
|---:|---:|---:|---:|---:|
| 8 | 11.7 µs | 6.8 µs | 5.7 µs | 0.6 µs |
| 16 | 40.4 µs | 21.3 µs | 19.7 µs | 1.1 µs |
| 32 | 148 µs | 79 µs | 83 µs | 3.2 µs |

The current implementation stores neighbors in one flat array. These timings do
not isolate the effect of that change or bound worst-case latency.

## VI. Known limitations

- Injection reads `unlocked` values written by the previous event's erosion, so unlock takes effect one event later.
- An anchor at the exact `Pi == D` threshold unlocks with zero erosion. While unlocked it skips pressure updates and can remain unlocked until demoted.
- The anchor cap is checked as `count(A) <= (cells + 1) / 2` in `check` and `count(A) <= N*N / 2` in stream checks; these bounds agree for the tested even-sized grids.
- At 32×32, adjacent shifts did not unlock an anchor in 300 events in any of 50 seeds. Neighbor spacing `1/31` is below `σ = 1/16`, making pressure gain per event small.
- Old anchors are retained. The 3,000-event sweeps reached 109/128 max anchors (256 cells) at 16×16 and 475/512 max anchors (1,024 cells) at 32×32.
- Both Rescorla–Wagner baselines (`α = .25` and `α = .65`) have lower RMSE than PD0 at both benchmark sizes. PD0 does improve over its own `use_d = false` ablation.
- One-step A→B→A recall was 1/50 at 16×16 and 0/50 at 32×32; the forecast reached A's column after a median of 9 and 16 return cues. Retained anchors slow the return by design, but the cost is real when the old regime comes back abruptly.
- The surprise bonus can exceed an individual cell's capacity; overflow is returned to the reservoir during the same event.
- `step_event` defaults `u_hat` to `readout(true)`, even when a caller otherwise uses `use_d = false`.

## VII. Formal proofs

These results follow from the [update rules](src/lib.rs) for a lattice started
by its constructor. They assume valid inputs and exact arithmetic without
overflow. They are not machine-checked proofs of the Rust implementation or
claims about forecasting accuracy.

### VII.A. Where the mass goes

**Claim.** Write $M=\sum_i D_i$ for cell mass and $B$ for reservoir mass.
Injection adds exactly $Q$ to $M+B$; every later phase leaves it unchanged.
After $t$ events, $M+B=tQ$, with $0\le D_i\le Q$ and $B\ge 0$.

**Proof.** Start with $M=B=0$. In injection, let $b$ be the bonus drawn from the
reservoir (zero if no cell gets it), and $a$ the total accepted into cells
after blocking and clipping. The cells gain $a$. The reservoir first loses
$b$, then gains $Q+b-a$. Thus

$$
\Delta(M+B) = a-b+(Q+b-a) = Q.
$$

The bonus is at most $B$, and the accepted mass is at most the $Q+b$ offered.
Each cell accepts at most its spare capacity. Erosion and moat draining debit
only existing cell mass and credit the same amount to the reservoir. In
siphoning, each donor gives up at most its snapshot mass. The integer split
floors each share and distributes the remaining quanta, so the shares sum to
the amount removed. Each recipient accepts at most its snapshot headroom;
the reservoir gets the rest. Curiosity changes only receptivity. This
preserves the bounds in every phase and gives the balance by induction.

### VII.B. Full anchors and empty moats

**Claim.** After settling, all anchors are full, none share an edge, and
every defended neighbor is empty. On an $N\times N$ lattice there can be
at most $\lceil N^2/2\rceil$ anchors.

**Proof.** The lattice starts with no anchors. Injection, erosion and siphoning
do not change anchor flags. Admission first removes underfull anchors and
then adds only full cells with no current anchor neighbor. Checking each
insertion against the flags left by earlier insertions preserves
nonadjacency. Admission finally drains defended neighbors, all of which are
non-anchors. Curiosity changes neither the flags nor the masses.

Traverse the grid row by row, reversing direction on alternate rows. Every
consecutive pair shares an edge, including across row boundaries. Pair off
consecutive cells along that path; each pair can hold at most one anchor,
as can the single leftover cell when $N$ is odd. This gives the bound.
The mass budget in VII.A also gives at most $t$ anchors after $t$ events,
since each one holds $Q$.

### VII.C. Why settling ends

**Claim.** A settling loop reaches a pass with no mass movement in finitely
many passes.

**Proof.** Order states by the pair $(B,\sum_i D_i^2)$, comparing reservoir
mass first. During settling, nothing withdraws from the reservoir. If a
pass rejects any siphoned mass or drains a moat, $B$ strictly increases.

Otherwise all transfers stay in the cells. Write $d_i$ for each cell's
snapshot mass, $f_{ji}$ for quanta sent from $j$ to $i$, and $\delta_i$ for
the net change at $i$. A positive transfer requires $d_i>d_j$, even if a
cell both sends and receives in the same pass. If any mass moves, then

$$
\sum_i (d_i+\delta_i)^2-\sum_i d_i^2
=2\sum_{j\to i} f_{ji}(d_i-d_j)+\sum_i\delta_i^2>0.
$$

So every pass that moves mass strictly increases the pair. Both entries are
bounded integers: by $tQ$ for $B$ and by $N^2Q^2$ for the sum of squares.
The loop therefore cannot keep moving mass forever. This is a termination
argument, not a practical latency bound.

### VII.D. When a locked anchor unlocks

**Claim.** Start with a full locked anchor at pressure $p<Q$ and repeat a
fixed normalized input. Let $\Delta$ be the strongest horizontal neighbor's
integer stimulus share minus the anchor's own share. If $\Delta\le 0$, the
anchor stays locked. If $\Delta>0$, it first unlocks during erosion on event
$\lceil (Q-p)/\Delta\rceil$.

**Proof.** The fixed stimulus gives the same shares on every event,
independently of the mass offers and the surprise bonus. While locked, the
anchor updates its pressure to $\max(0,\Pi+\Delta)$ before erosion. If the
updated pressure is below $Q$, erosion leaves it full. A full cell cannot
siphon toward a strictly stronger cell, and admission cannot demote it.
Thus the same update applies until the first threshold crossing.
For $\Delta\le 0$ pressure never rises. For $\Delta>0$ it reaches
$p+k\Delta$ on the $k$-th event up to that crossing. Erosion unlocks at
$\Pi\ge Q$, giving the stated event. Equality unlocks without removing
mass; unlocking alone does not imply demotion or takeover.

### VII.E. A forecast cannot see its own observation

**Claim.** For two successful runs of the same forecaster configuration
that agree through event $t-1$, the predictions returned by `observe` agree
through event $t$, even if the $t$-th inputs differ.

**Proof.** The shared prefix gives the same pre-event lattice and bounds
$L_{t-1},H_{t-1}$. With bounds present, `observe` forms its prediction from
the pre-event readout $\hat u_t$:

$$
\hat x_t=L_{t-1}+\hat u_t(H_{t-1}-L_{t-1}).
$$

Without bounds, both runs return `None`. The new input extends the bounds
used to normalize the update, but neither those new bounds nor the new
lattice are used in the prediction returned for that event. The same
argument applies to `r_pred`. The diagnostics and the next forecast can
depend on the new input.

## VIII. Reproducing the reference

Run the Rust suite with `cargo test --release -- --nocapture` to see the measured and expected values. The [invariant suite](tests/invariants.rs) checks conservation, anchor/moat rules, replay of the same stream, and that perturbing an observation cannot change any prediction already made before that value was seen. It also checks the locked README prefix and the exact bytes of all five [reference files](reference/). The 50-seed reversal, return and benchmark suites, and the `fsum_terms` checks, spread independent seeds or vectors across all cores and fold the results back in order, so the printed values do not depend on the thread count.

The reference target is `x86_64-pc-windows-msvc`. On other targets the suite still enforces structural invariants, but reports differences from platform-dependent goldens instead of treating them as invariant failures. The bitwise results depend on the platform math library; even Windows runtime updates or a different CPU math path can affect those comparisons.

To rerun the Python behavioral suite, benchmark, and fixture generator, use CPython 3.11.x. The frozen values came from 3.11.4. Python 3.12 changed how the built-in `sum()` adds floats, which can change how quanta are allocated and therefore the trajectory. Do not run the assertion suite with `-O`. One fixture differs in its last digit: `make_goldens.py` reports the 32×32 seed-102 trace RMSE as `23.038301953271272` because `statistics.mean` rounds the exact mean once, while the Rust test computes `fsum(..) / n` and gets `23.03830195327127`. The predictions behind that RMSE match bit for bit.

```sh
cd reference
python -B pd0_ref_tests.py
python -B pd0_benchmark.py
python -B make_goldens.py
```

## Conclusion

Conservation makes every update accountable. The same mechanism that preserves
a peak through noise can delay a real change. The [tests](tests/invariants.rs)
measure both, rather than treating persistence itself as predictive accuracy.

## Acknowledgements

The [reference implementation](reference/) supplies the independent numerical
fixtures for the Rust port.
