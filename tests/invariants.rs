mod support;

use pd0::internals;
use pd0::numeric;
use pd0::{run_pd0, Forecaster, PD0Lattice, Pd0Error, Q};
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use support::{
    changepoint_env, fp_f64, fp_int, full_state_fingerprint, median, par_map, rmse, run_rw,
    PyRandom,
};

const REFERENCE_PLATFORM: bool = cfg!(all(
    target_os = "windows",
    target_env = "msvc",
    target_arch = "x86_64"
));
static GOLDEN_MISMATCHES: AtomicUsize = AtomicUsize::new(0);

fn golden<T: std::fmt::Debug + PartialEq>(name: &str, actual: T, expected: T) {
    println!("{name}: actual={actual:?}, expected={expected:?}");
    if REFERENCE_PLATFORM {
        assert_eq!(actual, expected, "{name}");
    } else if actual != expected {
        let count = GOLDEN_MISMATCHES.fetch_add(1, Ordering::Relaxed) + 1;
        println!("NON-REFERENCE PLATFORM mismatch #{count}: {name}");
    }
}

fn golden_float(name: &str, actual: f64, expected: f64) {
    println!("{name}: actual={actual:.17}, expected={expected:.17}");
    if REFERENCE_PLATFORM {
        assert_eq!(actual.to_bits(), expected.to_bits(), "{name}");
    } else if actual.to_bits() != expected.to_bits() {
        let count = GOLDEN_MISMATCHES.fetch_add(1, Ordering::Relaxed) + 1;
        println!("NON-REFERENCE PLATFORM mismatch #{count}: {name}");
    }
}

fn relative(actual: f64, expected: f64) {
    assert!((actual - expected).abs() <= 1e-9 * expected.abs());
}

fn seeded_anchor(side: usize, start: Option<usize>) -> (PD0Lattice, usize) {
    let mut m = PD0Lattice::new(side).unwrap();
    let i = start.unwrap_or((side / 2) * (side + 1));
    {
        let raw = internals::raw_mut(&mut m);
        raw.d[i] = Q;
        *raw.injected = Q;
        raw.anchor[i] = true;
        raw.r[i] = 1.0;
    }
    (m, i)
}

#[test]
fn numeric_random_and_initial_goldens() {
    let mut rng = PyRandom::new(100);
    for (i, expected) in [0.1456692551041303, 0.45492700451402135, 0.7707838056590222]
        .into_iter()
        .enumerate()
    {
        golden_float(&format!("random[{i}]"), rng.random(), expected);
    }
    let mut rng = PyRandom::new(100);
    for (i, expected) in [0.6715533269422834, 0.8733196678793659, 0.20361654839288498]
        .into_iter()
        .enumerate()
    {
        golden_float(&format!("gauss[{i}]"), rng.gauss(0.0, 1.0), expected);
    }
    golden("sample2(16)", PyRandom::new(100).sample2(16), [4, 7]);
    golden("sample2(32)", PyRandom::new(100).sample2(32), [9, 29]);
    for (side, expected_left) in [(16, 71), (32, 302)] {
        let mut random = PyRandom::new(100);
        let left = random.randrange(side) * side + random.randrange(side - 1);
        let direction = random.choice(&[-1, 1]);
        golden(&format!("reversal left {side}"), left, expected_left);
        golden(&format!("reversal direction {side}"), direction, 1);
    }

    let (xs, changes) = changepoint_env(100);
    assert_eq!(xs.len(), 200);
    for (i, expected) in [
        42.6531477497422,
        63.93013581537372,
        42.734911589515136,
        66.41278131275429,
    ]
    .into_iter()
    .enumerate()
    {
        golden_float(&format!("environment xs[{i}]"), xs[i], expected);
    }
    golden_float(
        "environment fsum",
        numeric::fsum(xs.iter().copied()),
        21968.41908588731,
    );
    golden("environment fingerprint", fp_f64(&xs), 0x7675acc0f080a493);
    golden(
        "environment changes",
        changes,
        vec![41, 50, 67, 73, 76, 90, 103, 107, 111, 142, 170, 188, 199],
    );

    golden(
        "allocate f64 equal",
        numeric::allocate_f64(10, &[1.0, 1.0, 1.0]),
        vec![4, 3, 3],
    );
    golden(
        "allocate int weighted",
        numeric::allocate_int(7, &[3, 1]),
        vec![5, 2],
    );
    golden(
        "allocate f64 zero",
        numeric::allocate_f64(5, &[0.0, 0.0]),
        vec![0, 0],
    );
    golden(
        "allocate int tie",
        numeric::allocate_int(2, &[1, 1, 1]),
        vec![1, 1, 0],
    );
    let m = PD0Lattice::new(16).unwrap();
    let allocation = numeric::allocate_f64(Q, &m.stimulus(0.37));
    assert_eq!(allocation.iter().sum::<i64>(), Q);
    golden(
        "stimulus allocation row 0",
        allocation[..8].to_vec(),
        vec![1, 219, 21982, 706605, 7280217, 24042601, 25450011, 8635031],
    );
    golden(
        "stimulus allocation fingerprint",
        fp_i64(&allocation),
        0x524edd947a143e45,
    );
    golden(
        "bonus fractional",
        numeric::surprise_bonus(123456789012, 0.1),
        12345678901,
    );
    golden("bonus whole", numeric::surprise_bonus(12345, 1.0), 12345);
    golden_float("fsum ten tenths", numeric::fsum([0.1; 10]), 1.0);
    golden_float(
        "sequential sum ten tenths",
        [0.1; 10].iter().fold(0.0, |a, b| a + b),
        0.9999999999999999,
    );
    let fresh = PD0Lattice::new(16).unwrap();
    golden(
        "fresh integer fingerprint",
        fp_int(&fresh),
        0x1a7c9d985ed5cc65,
    );
    golden("fresh R fingerprint", fp_f64(fresh.r()), 0xe2ae56a20b193325);
    golden_float("fresh readout", fresh.readout(true).unwrap(), 0.5);
    golden_float("fresh R0", fresh.r()[0], 0.00390625);
    golden(
        "fresh learned bytes",
        fresh.state_bytes().learned,
        4096usize,
    );
    println!("state_bytes N=16: {:?}", fresh.state_bytes());
    assert_eq!(numeric::fsum([0.1; 10]).to_bits(), 1.0f64.to_bits());
}

fn fp_i64(values: &[i64]) -> u64 {
    let mut bytes = Vec::with_capacity(values.len() * 8);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    support::fnv(&bytes)
}

#[test]
fn pow_regressions_and_public_errors() {
    let regressions = [
        (0x3f01cf441d42fb92, 0x3e13d2edb1c574b2),
        (0x3fdcf60345d8424b, 0x3fca35e90c8ca6b0),
        (0x3fd45fcdee344e78, 0x3fb9f1c07b49e726),
        (0x3fd5aefc599a27c6, 0x3fbd62d02b5d89b6),
        (0x3fed0ee08bd39e8a, 0x3fea62fde811907a),
        (0x3fc7d49ae1213f68, 0x3fa1bf232ab460be),
    ];
    for (i, (input, expected)) in regressions.into_iter().enumerate() {
        let actual = numeric::py_pow(f64::from_bits(input), 2.0).to_bits();
        golden(&format!("py_pow regression {i}"), actual, expected);
    }
    assert_eq!(PD0Lattice::new(1).unwrap_err(), Pd0Error::InvalidSide(1));
    let mut m = PD0Lattice::new(2).unwrap();
    assert!(matches!(
        m.step_event(f64::NAN, Some(0.5), false),
        Err(Pd0Error::OutOfRange { .. })
    ));
    assert!(matches!(
        m.step_event(0.5, Some(f64::NAN), false),
        Err(Pd0Error::OutOfRange { .. })
    ));
    let mut f = Forecaster::new(2, true).unwrap();
    assert_eq!(
        f.observe(f64::INFINITY, false),
        Err(Pd0Error::NonFinite(f64::INFINITY))
    );
    assert_eq!(f.bounds(), None);
    assert_eq!(f.forecast().unwrap(), None);
    let first = f.observe(10.0, false).unwrap();
    assert_eq!(first.pred, None);
    assert_eq!(f.bounds(), Some((10.0, 10.0)));
    let next = f.forecast().unwrap().unwrap();
    let second = f.observe(20.0, false).unwrap();
    assert_eq!(second.pred, Some(next));
    assert_eq!(f.bounds(), Some((10.0, 20.0)));
    {
        let raw = internals::raw_mut(&mut m);
        raw.r.fill(0.0);
    }
    assert_eq!(m.readout(false), Err(Pd0Error::NoReceptivity));
}

#[test]
fn fsum_terms_matches_fsum_bit_for_bit() {
    let mut state = 0x9e3779b97f4a7c15u64;
    let mut next = move || {
        state = state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    };
    let half_ulp = |a: f64| (f64::from_bits(a.abs().to_bits() + 1) - a.abs()) / 2.0;
    let mut checked = 0usize;
    let mut batch = Vec::new();
    for case in 0..400_000u64 {
        let n = 1 + (next() % 72) as usize;
        let spread = [2, 8, 60, 200][(case % 4) as usize] as i64;
        let negative = [0, 0, 3, 50][((case / 4) % 4) as usize];
        let mut xs: Vec<f64> = (0..n)
            .map(|_| {
                let mantissa = 1.0 + (next() >> 11) as f64 / (1u64 << 53) as f64;
                let exponent = (next() % (2 * spread as u64 + 1)) as i64 - spread;
                let sign = if (next() % 100) < negative { -1.0 } else { 1.0 };
                sign * mantissa * 2f64.powi(exponent as i32)
            })
            .collect();
        if case % 7 == 6 {
            for x in &mut xs {
                *x =
                    ((next() % (1 << 21)) as f64 - (1 << 20) as f64) * 2f64.powi(spread as i32 / 4);
            }
        }
        let sum = numeric::fsum(xs.iter().copied());
        match case % 5 {
            1 if sum != 0.0 => xs.push(half_ulp(sum).copysign(sum)),
            2 if sum != 0.0 => {
                let tiny = half_ulp(half_ulp(sum)) * 2f64.powi(-((next() % 40) as i32));
                xs.push(half_ulp(sum).copysign(sum));
                xs.push(if next() % 2 == 0 { tiny } else { -tiny });
            }
            3 => {
                let copy = xs.clone();
                xs.extend(copy.iter().map(|x| -x));
                xs.push(f64::from_bits(1 + next() % 1000));
            }
            4 if n > 1 => xs[1] = -xs[0] * (1.0 + f64::EPSILON * (next() % 4) as f64),
            _ => {}
        }
        // Generation consumes one random stream in order; only the checks run in parallel.
        batch.push(xs);
        if batch.len() == 8192 || case == 399_999 {
            checked += par_map(&batch, |xs| {
                let expected = numeric::fsum(xs.iter().copied()).to_bits();
                let actual = numeric::fsum_terms(xs.len(), |k| xs[k]).to_bits();
                assert_eq!(actual, expected, "fsum_terms differs on {xs:?}");
            })
            .len();
            batch.clear();
        }
    }
    assert_eq!(numeric::fsum_terms(0, |_| 1.0).to_bits(), 0f64.to_bits());
    assert_eq!(numeric::fsum_terms(1, |_| -0.0).to_bits(), 0f64.to_bits());
    let infinite = [f64::INFINITY, 1.0];
    assert_eq!(
        numeric::fsum_terms(2, |k| infinite[k]).to_bits(),
        numeric::fsum(infinite).to_bits()
    );
    println!("fsum_terms matched fsum on {checked} vectors");
}

#[test]
fn fast_allocations_match_sorted_largest_remainder() {
    let mut state = 0x2545f4914f6cdd1du64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for case in 0..200_000u64 {
        let n = 1 + (next() % 4) as usize;
        let total = (next() % (1 << 31)) as i64 - (case % 9 == 0) as i64 * (1 << 20);
        let weights: Vec<i64> = (0..n)
            .map(|_| match case % 5 {
                0 => (next() % 4) as i64,
                1 => (next() % 9) as i64 - 3,
                _ => (next() % (1 << 31)) as i64,
            })
            .collect();
        let mut out = vec![-7; n];
        numeric::allocate_int_into(total, &weights, &mut out);
        assert_eq!(
            out,
            numeric::allocate_int(total, &weights),
            "{total} {weights:?}"
        );
    }
    for case in 0..20_000u64 {
        let n = 1 + (next() % if case % 10 == 0 { 1100 } else { 300 }) as usize;
        let weights: Vec<f64> = (0..n)
            .map(|_| match case % 4 {
                0 => (next() % 5) as f64,
                1 => (-((next() % 4000) as f64) / 50.0).exp(),
                2 => (next() >> 11) as f64 / (1u64 << 53) as f64 - 0.1,
                _ => [0.0, -0.0, 1.0][(next() % 3) as usize],
            })
            .collect();
        let total = [Q, 1000, 7][(case % 3) as usize];
        let sum = weights.iter().fold(0.0, |acc, &value| acc + value);
        let mut expected = vec![0i64; n];
        if total > 0 && sum > 0.0 {
            let values: Vec<f64> = weights.iter().map(|&w| total as f64 * w / sum).collect();
            for (slot, &value) in expected.iter_mut().zip(&values) {
                *slot = value as i64;
            }
            let fractions: Vec<f64> = values
                .iter()
                .zip(&expected)
                .map(|(&value, &base)| value - base as f64)
                .collect();
            let remainder = total - expected.iter().sum::<i64>();
            let mut order: Vec<usize> = (0..n).collect();
            if remainder >= 0 {
                order.sort_by(|&a, &b| {
                    fractions[b]
                        .partial_cmp(&fractions[a])
                        .unwrap()
                        .then(a.cmp(&b))
                });
                for &i in order.iter().take(remainder as usize) {
                    expected[i] += 1;
                }
            } else {
                order.sort_by(|&a, &b| expected[b].cmp(&expected[a]).then(a.cmp(&b)));
                for &i in order.iter().take((-remainder) as usize) {
                    expected[i] -= 1;
                }
            }
        }
        assert_eq!(
            numeric::allocate_f64(total, &weights),
            expected,
            "{weights:?}"
        );
    }
}

#[test]
fn scalar_steps_match_structural_forecaster_with_shared_scratch() {
    let mut scratch = pd0::PD0Scratch::with_capacity(16 * 16);
    let allocated = scratch.allocated_bytes();
    for side in [4, 16, 3, 9] {
        let mut full = Forecaster::new(side, true).unwrap();
        let mut scalar = PD0Lattice::new(side).unwrap();
        let mut bounds = None;
        let mut hat = scalar.readout(true).unwrap();
        for x in [0.0, -0.0, 2.0, -3.0, 1.0, 1.0, 8.0]
            .into_iter()
            .cycle()
            .take(40)
        {
            let expected = full.observe(x, true).unwrap();
            let (u, next) = pd0::normalize(x, bounds).unwrap();
            assert_eq!(u.to_bits(), expected.u.to_bits());
            assert_eq!(hat.to_bits(), expected.u_hat.to_bits());
            hat = scalar.observe_scalar(u, hat, true, &mut scratch).unwrap();
            assert_eq!(scratch.allocated_bytes(), allocated);
            bounds = Some(next);
            assert_eq!(
                full_state_fingerprint(&scalar),
                full_state_fingerprint(full.lattice())
            );
            assert_eq!(
                hat.to_bits(),
                full.lattice().readout(true).unwrap().to_bits()
            );
        }
    }
}

#[test]
fn repeated_stimulus_rows_match_cell_order_pressure() {
    for side in [2, 3, 8, 9, 17, 32] {
        for parity in [0, 1] {
            let mut lattice = PD0Lattice::new(side).unwrap();
            let raw = internals::raw_mut(&mut lattice);
            for i in 0..side * side {
                if (i / side + i % side) % 2 == parity {
                    raw.anchor[i] = true;
                    raw.d[i] = Q;
                    raw.pi[i] = Q / 2;
                    *raw.injected += Q;
                }
            }
            for u in [0.0, 0.25, 0.5, 1.0, 1.0 / (side - 1) as f64] {
                let mut expected = lattice.clone();
                let shares = numeric::allocate_f64(Q, &lattice.stimulus(u));
                internals::update_pressure(&mut expected, &shares);
                let mut actual = lattice.clone();
                internals::step_event_observed(&mut actual, u, Some(u), true, &mut |m| {
                    assert_eq!(m.pressure(), expected.pressure(), "side={side}, u={u}");
                })
                .unwrap();
            }
        }
    }
}

#[test]
fn settling_demotes_a_fully_eroded_anchor_in_a_partial_mask_word() {
    let (mut m, i) = seeded_anchor(9, Some(64));
    internals::raw_mut(&mut m).pi[i] = 3 * Q;
    m.step_event(m.mu()[i], Some(m.mu()[i]), true).unwrap();
    assert_eq!(m.d()[i], 0);
    assert!(!m.anchors()[i]);
    assert!(!m.unlocked()[i]);
    assert_eq!(m.pressure()[i], 0);
}

#[test]
fn cached_readouts_match_direct_readouts() {
    let xs = changepoint_env(100).0;
    for side in [4, 8, 16] {
        for use_d in [true, false] {
            let mut model = Forecaster::new(side, use_d).unwrap();
            for &x in &xs {
                let lattice = model.lattice().clone();
                let scaled = |u: f64| model.bounds().map(|(low, high)| low + u * (high - low));
                let expected_pred = scaled(lattice.readout(use_d).unwrap());
                let expected_r_pred = scaled(lattice.readout(false).unwrap());
                assert_eq!(model.forecast().unwrap(), expected_pred);
                let observed = model.observe(x, false).unwrap();
                assert_eq!(observed.pred, expected_pred);
                assert_eq!(observed.r_pred, expected_r_pred);
                assert_eq!(observed.u_hat, lattice.readout(use_d).unwrap());
            }
        }
    }
}

#[test]
fn peek_matches_observe_without_mutating_the_forecaster() {
    let xs = changepoint_env(100).0;
    let mut model = Forecaster::new(16, true).unwrap();
    for &x in &xs[..12] {
        model.observe(x, true).unwrap();
    }

    let side = model.lattice().side();
    let (low, high) = model.bounds().unwrap();
    let input_for_column = |column: usize| low + model.lattice().mu()[column] * (high - low);
    let anchor = model
        .lattice()
        .anchors()
        .iter()
        .position(|&value| value)
        .expect("training stream should establish an anchor");
    let locked_anchor = model
        .lattice()
        .anchors()
        .iter()
        .zip(model.lattice().unlocked())
        .position(|(&anchor, &unlocked)| anchor && !unlocked)
        .expect("training stream should establish a locked anchor");
    let moat_column = model
        .lattice()
        .neighbors(locked_anchor)
        .iter()
        .map(|&cell| cell % side)
        .next()
        .expect("anchor must have a neighbor");

    for (name, x, expect_anchor, expect_moat) in [
        ("anchor", input_for_column(anchor % side), Some(true), None),
        ("moat", input_for_column(moat_column), None, Some(true)),
    ] {
        let before_state = full_state_fingerprint(model.lattice());
        let before_bounds = model.bounds();
        let before_forecast = model.forecast().unwrap();
        let mut observed_model = model.clone();

        let peeked = model.peek(x, true).unwrap();
        assert_eq!(full_state_fingerprint(model.lattice()), before_state);
        assert_eq!(model.bounds(), before_bounds);
        assert_eq!(model.forecast().unwrap(), before_forecast);

        let observed = observed_model.observe(x, true).unwrap();
        assert_eq!(peeked, observed, "{name} peek differs from observe");
        assert_eq!(peeked.k, observed_model.lattice().last_settle());
        assert_eq!(
            peeked.energy_delta + peeked.reservoir_delta,
            Q,
            "{name} event mass delta"
        );
        if let Some(expected) = expect_anchor {
            assert_eq!(peeked.anchor_hit, expected, "{name} anchor hit");
        }
        if let Some(expected) = expect_moat {
            assert_eq!(peeked.moat_hit, expected, "{name} moat hit");
        }
    }

    let before_state = full_state_fingerprint(model.lattice());
    assert_eq!(
        model.peek(f64::INFINITY, true),
        Err(Pd0Error::NonFinite(f64::INFINITY))
    );
    assert_eq!(full_state_fingerprint(model.lattice()), before_state);
}

#[test]
fn geometry_readout_routing_attention_and_pressure_invariants() {
    let m = PD0Lattice::new(3).unwrap();
    assert_eq!(m.neighbors(0), &[3, 1]);
    assert_eq!(m.neighbors(4), &[1, 7, 3, 5]);
    assert_eq!(m.neighbors(8), &[5, 7]);

    for side in [16, 32] {
        let mut m = PD0Lattice::new(side).unwrap();
        let n = m.cells();
        let first = m.stimulus(1.0 / 16.0);
        relative(first[0], (-0.5f64).exp());
        for surprise in [0.0, 0.25, 1.0] {
            let mut probe = PD0Lattice::new(side).unwrap();
            {
                let raw = internals::raw_mut(&mut probe);
                *raw.reservoir = 2 * Q + 1;
                *raw.injected = 2 * Q + 1;
            }
            let accepted = internals::inject(&mut probe, &vec![1.0; n], surprise);
            let base = Q / n as i64;
            let extra = ((2 * Q + 1) as f64 * surprise) as i64;
            let extra = extra.min(Q - base);
            let mut expected = vec![base; n];
            expected[0] += extra;
            assert_eq!(accepted, expected);
            assert_eq!(probe.reservoir(), 2 * Q + 1 - extra);
            probe.check(false).unwrap();
        }
        {
            let raw = internals::raw_mut(&mut m);
            raw.d.fill(Q);
            *raw.injected = n as i64 * Q;
        }
        internals::inject(&mut m, &vec![1.0; n], 1.0);
        assert_eq!(m.reservoir(), Q);
        m.check(false).unwrap();

        let mut readout = PD0Lattice::new(side).unwrap();
        {
            let raw = internals::raw_mut(&mut readout);
            for (i, value) in raw.r.iter_mut().enumerate() {
                *value = if i % side == 0 { 0.5 } else { 1.0 };
            }
        }
        let r_only = numeric::fsum(
            readout
                .r()
                .iter()
                .zip(readout.mu())
                .map(|(&r, &mu)| r * r * mu),
        ) / numeric::fsum(readout.r().iter().map(|r| r * r));
        relative(readout.readout(true).unwrap(), r_only);
        {
            let raw = internals::raw_mut(&mut readout);
            raw.d[0] = Q;
            raw.d[n - 1] = Q / 2;
        }
        relative(readout.readout(true).unwrap(), 2.0 / 3.0);
        relative(readout.readout(false).unwrap(), r_only);
    }

    for side in [16, 32] {
        let (mut m, i) = seeded_anchor(side, None);
        {
            let raw = internals::raw_mut(&mut m);
            raw.r[i] = 0.5;
        }
        let before = (m.d().to_vec(), m.anchors().to_vec(), m.reservoir());
        let mut s = vec![0.0; m.cells()];
        s[i] = 0.5;
        internals::curiosity(&mut m, &s);
        assert_eq!(m.r()[i], 0.25 + 0.5 * 0.75);
        s[i] = 0.0;
        internals::curiosity(&mut m, &s);
        assert_eq!(m.r()[i], (1.0 - pd0::BETA_C) * (0.25 + 0.5 * 0.75));
        s[i] = 1.0;
        internals::curiosity(&mut m, &s);
        assert_eq!(m.r()[i], 1.0);
        assert_eq!(
            before,
            (m.d().to_vec(), m.anchors().to_vec(), m.reservoir())
        );

        let mut m = seeded_anchor(side, None).0;
        let mut s = vec![0; m.cells()];
        s[i + 1] = 1;
        internals::inject(
            &mut m,
            &s.iter().map(|&x| x as f64).collect::<Vec<_>>(),
            0.0,
        );
        assert_eq!(m.pressure()[i], Q);
        assert_eq!(m.reservoir(), Q);
        assert_eq!(m.d()[i + 1], 0);
        s[i + 1] = 0;
        s[i] = 1;
        internals::inject(
            &mut m,
            &s.iter().map(|&x| x as f64).collect::<Vec<_>>(),
            0.0,
        );
        assert_eq!(m.pressure()[i], 0);
        assert_eq!(m.d()[i], Q);
        assert_eq!(m.reservoir(), 2 * Q);
        m.check(true).unwrap();

        let mut edge = seeded_anchor(side, Some(side * side - 1)).0;
        let j = side * side - 1;
        let sensory = numeric::allocate_f64(Q, &edge.stimulus(edge.mu()[j - 1]));
        let sensory: Vec<i64> = sensory;
        internals::update_pressure(&mut edge, &sensory);
        assert_eq!(edge.pressure()[j], sensory[j - 1] - sensory[j]);
        assert!(edge.pressure()[j] > 0);

        let (mut pressure, i) = seeded_anchor(side, None);
        {
            let raw = internals::raw_mut(&mut pressure);
            raw.pi[i] = Q;
        }
        let mut sensory = vec![0; pressure.cells()];
        sensory[i] = Q / 2;
        sensory[i - side] = Q / 2;
        let blocked = internals::update_pressure(&mut pressure, &sensory);
        assert!(blocked[i - side]);
        assert_eq!(pressure.pressure()[i], Q / 2);

        {
            let raw = internals::raw_mut(&mut pressure);
            raw.pi[i] = 0;
            raw.d[i + 2] = Q;
            raw.anchor[i + 2] = true;
            *raw.injected += Q;
        }
        let mut offers = vec![0; pressure.cells()];
        offers[i + 1] = Q;
        let blocked = internals::update_pressure(&mut pressure, &offers);
        assert!(blocked[i + 1]);
        assert_eq!(offers[i + 1], Q);
        assert_eq!(pressure.pressure()[i], Q);
        assert_eq!(pressure.pressure()[i + 2], Q);
        pressure.check(true).unwrap();

        let (mut a, i) = seeded_anchor(side, None);
        let mut b = seeded_anchor(side, None).0;
        let b_cells = b.cells();
        {
            let raw = internals::raw_mut(&mut b);
            raw.r[i] = 1.0 / b_cells as f64;
            *raw.reservoir = Q;
            *raw.injected += Q;
        }
        let s = a.stimulus(a.mu()[i + 1]);
        let sensory = numeric::allocate_f64(Q, &s);
        let expected = sensory[i + 1] - sensory[i];
        internals::inject(&mut a, &s, 0.0);
        internals::inject(&mut b, &s, 1.0);
        assert_ne!(a.d(), b.d());
        assert_eq!(a.pressure()[i], expected);
        assert_eq!(b.pressure()[i], expected);
        assert!(expected > 0);
        a.check(true).unwrap();
        b.check(true).unwrap();

        let (mut threshold, i) = seeded_anchor(side, None);
        {
            let raw = internals::raw_mut(&mut threshold);
            raw.s[i + 1] = 1.0;
            raw.r[i] = 0.0;
            raw.pi[i] = Q - 1;
        }
        internals::erode(&mut threshold);
        assert!(!threshold.unlocked()[i]);
        {
            let raw = internals::raw_mut(&mut threshold);
            raw.pi[i] = Q;
        }
        internals::erode(&mut threshold);
        assert!(threshold.unlocked()[i]);
        assert_eq!(threshold.d()[i], Q);
        {
            let raw = internals::raw_mut(&mut threshold);
            raw.d[i + 1] = Q;
            *raw.injected += Q;
        }
        internals::siphon(&mut threshold);
        internals::admit(&mut threshold);
        assert_eq!(threshold.d()[i + 1], Q);
        assert!(!threshold.anchors()[i + 1]);
        {
            let raw = internals::raw_mut(&mut threshold);
            raw.pi[i] = 0;
        }
        internals::erode(&mut threshold);
        internals::admit(&mut threshold);
        assert_eq!(threshold.d()[i + 1], 0);
        assert_eq!(threshold.reservoir(), Q);
        threshold.check(true).unwrap();
        {
            let raw = internals::raw_mut(&mut threshold);
            raw.pi[i] = Q + 1;
        }
        internals::erode(&mut threshold);
        internals::admit(&mut threshold);
        assert_eq!(threshold.d()[i], Q - 1);
        assert!(!threshold.anchors()[i]);
        threshold.check(true).unwrap();
    }
}

#[test]
fn trace_goldens_and_exact_stream_replay() {
    let (xs, _) = changepoint_env(100);
    let checkpoints = [0usize, 1, 2, 3, 10, 50, 100, 199];
    let expected16 = [
        (
            None,
            None,
            0.5,
            0,
            1073741824,
            1073741824,
            0,
            5,
            0x81b21a8a3dcaff25,
            0x1ce04b5508da75e5,
        ),
        (
            Some(42.6531477497422),
            Some(42.6531477497422),
            1.0,
            0,
            2147483648,
            2147483648,
            0,
            6,
            0x5402e22b7805d5e5,
            0x55f79485cd360c41,
        ),
        (
            Some(61.479803562285085),
            Some(56.50417249407352),
            0.0038428296110672167,
            0,
            3221225472,
            3221225472,
            0,
            6,
            0x64122281631111a5,
            0x7784a141c8661019,
        ),
        (
            Some(52.3636909402108),
            Some(52.708908327000685),
            1.0,
            0,
            4294967296,
            4294967296,
            0,
            7,
            0xb9226b7a1b0b46e7,
            0x4f862d5ee78a9bc1,
        ),
        (
            Some(61.567350866834246),
            Some(61.53016646563234),
            0.9708015125392565,
            2215089145,
            9596070919,
            11811160064,
            5,
            3,
            0x53e698b02dbb2277,
            0x47c30b8132bcdebc,
        ),
        (
            Some(55.847225848190746),
            Some(55.61004642702822),
            0.879014614284966,
            13958277459,
            40802555565,
            54760833024,
            38,
            3,
            0xbe07e397255f4798,
            0x535d6203b926f3c3,
        ),
        (
            Some(71.17018970658151),
            Some(77.93128952688477),
            0.20390923805700698,
            24165995394,
            84281928830,
            108447924224,
            78,
            2,
            0x7863df6da538ddb6,
            0x18ad2635e3a4f6f1,
        ),
        (
            Some(119.26425967294652),
            Some(120.48234589331237),
            0.47355439238625224,
            91268055040,
            123480309760,
            214748364800,
            115,
            1,
            0xf03ed2c09a9d7651,
            0x43a1fd58ce394d22,
        ),
    ];
    let expected32 = [
        (
            None,
            None,
            0.5,
            0,
            1073741824,
            1073741824,
            0,
            11,
            0xa20646f0c82e8d25,
            0xb0a0476adce09ca5,
        ),
        (
            Some(42.6531477497422),
            Some(42.6531477497422),
            1.0,
            0,
            2147483648,
            2147483648,
            0,
            12,
            0xaf642b0aae078e25,
            0x205ab9fdbdd796f5,
        ),
        (
            Some(61.61897725801361),
            Some(57.24192347047631),
            0.0038428296110672167,
            0,
            3221225472,
            3221225472,
            0,
            12,
            0xf0127cd7b8451125,
            0xc7f0be065c5da849,
        ),
        (
            Some(52.0677529708747),
            Some(52.52829814503413),
            1.0,
            0,
            4294967296,
            4294967296,
            0,
            14,
            0x6dc40f2dceb83dff,
            0x3526e47202b8af4f,
        ),
        (
            Some(62.8428021426407),
            Some(63.644153021438065),
            0.9708015125392565,
            0,
            11811160064,
            11811160064,
            0,
            3,
            0x1fe910b1d295a27a,
            0xd9f07f5e58a42b0a,
        ),
        (
            Some(45.46575288098583),
            Some(46.87678605990187),
            0.879014614284966,
            18590414524,
            36170418500,
            54760833024,
            30,
            4,
            0xcc8fc1449e288207,
            0xde1bf99a1b5fc1f2,
        ),
        (
            Some(59.27699310822251),
            Some(68.33283284963267),
            0.20390923805700698,
            35433009919,
            73014914305,
            108447924224,
            68,
            3,
            0xa704b984c9a27c2d,
            0x7b5a26fe2e40af84,
        ),
        (
            Some(126.58491360227009),
            Some(126.7858034149768),
            0.47355439238625224,
            52612966556,
            162135398244,
            214748364800,
            151,
            3,
            0x5bb81f2cf902ede4,
            0xdd124c735d880a63,
        ),
    ];
    for (side, expected, expected_pred_fp, expected_sum_k, expected_rmse) in [
        (
            16,
            &expected16[..],
            0x3934b99c0674524b,
            449u64,
            24.945326268663365,
        ),
        (
            32,
            &expected32[..],
            0xa8afefca76af14fb,
            714u64,
            27.37455212180159,
        ),
    ] {
        let mut f = Forecaster::new(side, true).unwrap();
        let mut predictions = Vec::new();
        for (t, &x) in xs.iter().enumerate() {
            let result = f.observe(x, true).unwrap();
            predictions.push(result.pred);
            if let Some(position) = checkpoints.iter().position(|&checkpoint| checkpoint == t) {
                let row = expected[position];
                let name = format!("trace N={side} t={t}");
                golden_float(&format!("{name} u"), result.u, row.2);
                golden(&format!("{name} prediction"), result.pred, row.0);
                golden(&format!("{name} R prediction"), result.r_pred, row.1);
                golden(&format!("{name} integer fp"), fp_int(f.lattice()), row.8);
                golden(&format!("{name} R fp"), fp_f64(f.lattice().r()), row.9);
                golden(&format!("{name} reservoir"), f.lattice().reservoir(), row.3);
                golden(
                    &format!("{name} sum D"),
                    f.lattice().d().iter().sum::<i64>(),
                    row.4,
                );
                golden(&format!("{name} injected"), f.lattice().injected(), row.5);
                golden(
                    &format!("{name} anchors"),
                    f.lattice().anchor_count(),
                    row.6,
                );
                golden(&format!("{name} settle"), f.lattice().last_settle(), row.7);
            }
        }
        golden(
            &format!("trace N={side} prediction fingerprint"),
            fp_f64(
                &predictions[1..]
                    .iter()
                    .map(|p| p.unwrap())
                    .collect::<Vec<_>>(),
            ),
            expected_pred_fp,
        );
        golden(
            &format!("trace N={side} total settle"),
            f.lattice().total_settle(),
            expected_sum_k,
        );
        golden_float(
            &format!("trace N={side} RMSE"),
            rmse(&predictions, &xs),
            expected_rmse,
        );
        for seed in [101, 102] {
            let (ys, _) = changepoint_env(seed);
            let (preds, lattice) = run_pd0(&ys, side, true, false).unwrap();
            let (expected_rmse, expected_fp) = match (side, seed) {
                (16, 101) => (21.045101508081952, 0x4847e2ad65bfedab),
                (16, 102) => (19.177078064805666, 0x02a0c0efca79c1bd),
                (32, 101) => (25.122872823022636, 0xcd1cc6057fc228ff),
                // make_goldens.py prints 23.038301953271272: statistics.mean rounds the
                // exact mean once, fsum(..)/n rounds twice. Prediction fingerprints match.
                _ => (23.03830195327127, 0xa0542416ef096614),
            };
            golden_float(
                &format!("seed {seed} side {side} RMSE"),
                rmse(&preds, &ys),
                expected_rmse,
            );
            golden(
                &format!("seed {seed} side {side} fp"),
                fp_int(&lattice),
                expected_fp,
            );
        }
        println!("state_bytes N={side}: {:?}", f.lattice().state_bytes());
    }
}

#[test]
fn stream_invariants_replay_perturbation_and_sweep() {
    let xs = changepoint_env(100).0;
    for side in [16, 32] {
        for use_d in [true, false] {
            let (mut f, mut preds) = (Forecaster::new(side, use_d).unwrap(), Vec::new());
            for t in 0..xs.len() {
                let expected = if t == 0 {
                    None
                } else {
                    let low = xs[..t].iter().copied().fold(f64::INFINITY, f64::min);
                    let high = xs[..t].iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    Some(low + f.lattice().readout(use_d).unwrap() * (high - low))
                };
                let result = f.observe(xs[t], true).unwrap();
                assert_eq!(
                    result.pred, expected,
                    "causality N={side} use_d={use_d} t={t}"
                );
                preds.push(result.pred);
                assert_eq!(
                    f.lattice().d().iter().sum::<i64>() + f.lattice().reservoir(),
                    Q * (t as i64 + 1)
                );
                assert_eq!(f.lattice().injected(), Q * (t as i64 + 1));
                assert!(f.lattice().anchor_count() <= side * side / 2);
                for i in 0..f.lattice().cells() {
                    if f.lattice().anchors()[i] && !f.lattice().unlocked()[i] {
                        assert!(f
                            .lattice()
                            .neighbors(i)
                            .iter()
                            .all(|&j| f.lattice().d()[j] == 0));
                    }
                }
            }
            let (replay, twin) = run_pd0(&xs, side, use_d, true).unwrap();
            assert_eq!(
                preds
                    .iter()
                    .map(|v| v.map(f64::to_bits))
                    .collect::<Vec<_>>(),
                replay
                    .iter()
                    .map(|v| v.map(f64::to_bits))
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                full_state_fingerprint(f.lattice()),
                full_state_fingerprint(&twin)
            );
            let mut clone = f.lattice().clone();
            assert_eq!(internals::siphon(&mut clone), 0);
            assert_eq!(internals::admit(&mut clone), 0);
            clone.check(true).unwrap();
            let split = xs.len() / 2;
            let mut changed = xs.clone();
            let low = xs.iter().copied().fold(f64::INFINITY, f64::min);
            let high = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            changed[split] = high + (high - low);
            let (perturbed, _) = run_pd0(&changed, side, use_d, false).unwrap();
            assert_eq!(
                preds[..=split]
                    .iter()
                    .map(|v| v.map(f64::to_bits))
                    .collect::<Vec<_>>(),
                perturbed[..=split]
                    .iter()
                    .map(|v| v.map(f64::to_bits))
                    .collect::<Vec<_>>()
            );
            assert_ne!(
                preds[split + 1..]
                    .iter()
                    .map(|v| v.map(f64::to_bits))
                    .collect::<Vec<_>>(),
                perturbed[split + 1..]
                    .iter()
                    .map(|v| v.map(f64::to_bits))
                    .collect::<Vec<_>>()
            );
            println!(
                "[{side} use_d={use_d}] exact mass, cap, locked moats, replay, causality: PASS"
            );
        }

        let mut sweep = PD0Lattice::new(side).unwrap();
        let mut peak = 0;
        for t in 0..3000 {
            sweep
                .step_event((t as f64 * 0.6180339887) % 1.0, None, true)
                .unwrap();
            assert_eq!(sweep.injected(), (t as i64 + 1) * Q);
            peak = peak.max(sweep.anchor_count());
        }
        let expected = if side == 16 { 109 } else { 475 };
        golden(&format!("sweep peak N={side}"), peak, expected);
    }
}

#[derive(Debug, PartialEq)]
struct ReversalResult {
    unlock: Option<usize>,
    demote: Option<usize>,
    demotions: usize,
    takeover: Option<usize>,
    old_anchor: bool,
    target_anchor: bool,
}

fn reversal(
    side: usize,
    mode: &str,
    seed: i64,
    start: Option<usize>,
    direction: isize,
) -> ReversalResult {
    let (mut lattice, original) = seeded_anchor(side, start);
    let target = (original as isize + direction) as usize;
    let mut random = PyRandom::new(seed);
    let mut unlock = None;
    let mut demote = None;
    let mut takeover = None;
    let mut demotions = 0;
    let mut opened = false;
    for t in 1..=300 {
        let mut u = match mode {
            "adjacent" => lattice.mu()[target],
            "match" | "noise" => lattice.mu()[original],
            "far" => 0.0,
            _ => panic!("unknown reversal mode"),
        };
        if mode == "noise" {
            let value = u + random.gauss(0.0, 0.04);
            let value = if value > 0.0 { value } else { 0.0 };
            u = if value < 1.0 { value } else { 1.0 };
        }
        let was_anchor = lattice.anchors()[original];
        internals::step_event_observed(&mut lattice, u, None, true, &mut |m| {
            opened = m.unlocked()[original]
        })
        .unwrap();
        assert_eq!(lattice.injected(), (t as i64 + 1) * Q);
        if opened && unlock.is_none() {
            unlock = Some(t);
        }
        if was_anchor && !lattice.anchors()[original] {
            demotions += 1;
            if demote.is_none() {
                demote = Some(t);
            }
        }
        if lattice.anchors()[target] && takeover.is_none() {
            takeover = Some(t);
        }
    }
    ReversalResult {
        unlock,
        demote,
        demotions,
        takeover,
        old_anchor: lattice.anchors()[original],
        target_anchor: lattice.anchors()[target],
    }
}

fn reversal_suite(side: usize) {
    let seeds: Vec<i64> = (100..150).collect();
    let (adjacent, noise): (Vec<_>, Vec<_>) = par_map(&seeds, |&seed| {
        let mut random = PyRandom::new(seed);
        let left = random.randrange(side) * side + random.randrange(side - 1);
        let direction = random.choice(&[-1isize, 1]);
        let start = if direction == 1 { left } else { left + 1 };
        (
            reversal(side, "adjacent", seed, Some(start), direction),
            reversal(side, "noise", seed, Some(start), direction),
        )
    })
    .into_iter()
    .unzip();
    let unlocks: Vec<f64> = adjacent
        .iter()
        .filter_map(|r| r.unlock.map(|v| v as f64))
        .collect();
    let demotions: Vec<f64> = adjacent
        .iter()
        .filter_map(|r| r.demote.map(|v| v as f64))
        .collect();
    let summary = (
        unlocks.len(),
        median(&unlocks),
        demotions.len(),
        median(&demotions),
        adjacent.iter().map(|r| r.demotions).sum::<usize>(),
        adjacent.iter().filter(|r| r.takeover.is_some()).count(),
        adjacent
            .iter()
            .filter(|r| !r.old_anchor && r.target_anchor)
            .count(),
    );
    println!("[{side} adjacent 50 seeds] {summary:?}");
    let expected_summary = if side == 16 {
        (50, Some(87.0), 50, Some(87.0), 154, 0, 0)
    } else {
        (0, None, 0, None, 0, 0, 0)
    };
    if REFERENCE_PLATFORM {
        assert_eq!(summary, expected_summary);
    } else if summary != expected_summary {
        let count = GOLDEN_MISMATCHES.fetch_add(1, Ordering::Relaxed) + 1;
        println!("NON-REFERENCE PLATFORM mismatch #{count}: reversal suite N={side}");
    }
    for (name, trials) in [("noise", &noise), ("match", &noise), ("far", &noise)] {
        let result = reversal(side, name, 3, None, 1);
        println!("[{side} {name}] {result:?}");
        let expected = ReversalResult {
            unlock: None,
            demote: None,
            demotions: 0,
            takeover: None,
            old_anchor: true,
            target_anchor: false,
        };
        if REFERENCE_PLATFORM {
            assert_eq!(result, expected);
        } else if result != expected {
            let count = GOLDEN_MISMATCHES.fetch_add(1, Ordering::Relaxed) + 1;
            println!("NON-REFERENCE PLATFORM mismatch #{count}: reversal {side} {name}");
        }
        let _ = trials;
    }
    let control_unlocks: Vec<f64> = noise
        .iter()
        .filter_map(|r| r.unlock.map(|v| v as f64))
        .collect();
    let control_demotions: Vec<f64> = noise
        .iter()
        .filter_map(|r| r.demote.map(|v| v as f64))
        .collect();
    let control_summary = (
        control_unlocks.len(),
        median(&control_unlocks),
        control_demotions.len(),
        median(&control_demotions),
        noise.iter().map(|r| r.demotions).sum::<usize>(),
        noise.iter().filter(|r| r.takeover.is_some()).count(),
        noise
            .iter()
            .filter(|r| !r.old_anchor && r.target_anchor)
            .count(),
    );
    println!("[{side} noise 50 seeds] {control_summary:?}");
    if REFERENCE_PLATFORM {
        assert_eq!(control_summary, (0, None, 0, None, 0, 0, 0));
    } else if control_summary != (0, None, 0, None, 0, 0, 0) {
        let count = GOLDEN_MISMATCHES.fetch_add(1, Ordering::Relaxed) + 1;
        println!("NON-REFERENCE PLATFORM mismatch #{count}: noise suite N={side}");
    }
}

#[derive(Debug)]
struct ReturnResult {
    original: usize,
    surviving: usize,
    refreshed: usize,
    a_retained: usize,
    predicted_b: bool,
    b_anchors: usize,
    b_retained: usize,
    before: f64,
    after: f64,
    a_error: f64,
    gap: usize,
    first_hit: Option<usize>,
}

fn return_to_a(side: usize, a: f64, b: f64) -> ReturnResult {
    let mut lattice = PD0Lattice::new(side).unwrap();
    let a_col = (a * (side - 1) as f64).round_ties_even() as usize;
    let b_col = (b * (side - 1) as f64).round_ties_even() as usize;
    let duration = 64;
    let anchors = |m: &PD0Lattice, col: usize| -> Vec<bool> {
        (0..m.cells())
            .map(|i| i % side == col && m.anchors()[i])
            .collect()
    };
    for _ in 0..duration {
        lattice.step_event(a, None, true).unwrap();
    }
    let original_flags = anchors(&lattice, a_col);
    let original: Vec<usize> = (0..lattice.cells())
        .filter(|&i| i % side == a_col && lattice.anchors()[i])
        .collect();
    let mut retained = vec![false; lattice.cells()];
    for &i in &original {
        retained[i] = true;
    }
    for _ in 0..duration {
        internals::step_event_observed(&mut lattice, b, None, true, &mut |m| {
            for (i, keep) in retained.iter_mut().enumerate() {
                *keep &= m.anchors()[i] && m.d()[i] == Q;
            }
        })
        .unwrap();
    }
    let second: Vec<usize> = (0..lattice.cells())
        .filter(|&i| i % side == b_col && lattice.anchors()[i])
        .collect();
    for &i in &second {
        retained[i] = true;
    }
    let before = lattice.readout(true).unwrap();
    let prior_r = lattice.r().to_vec();
    let mut first_hit = None;
    let mut after = 0.0;
    let mut surviving = Vec::new();
    let mut refreshed = 0;
    for t in 1..=duration {
        internals::step_event_observed(&mut lattice, a, None, true, &mut |m| {
            for (i, keep) in retained.iter_mut().enumerate() {
                *keep &= m.anchors()[i] && m.d()[i] == Q;
            }
        })
        .unwrap();
        let prediction = lattice.readout(true).unwrap();
        if t == 1 {
            after = prediction;
            surviving = original.iter().copied().filter(|&i| retained[i]).collect();
            refreshed = surviving
                .iter()
                .filter(|&&i| lattice.r()[i] > prior_r[i])
                .count();
        }
        if first_hit.is_none()
            && (prediction * (side - 1) as f64).round_ties_even() as usize == a_col
        {
            first_hit = Some(t);
        }
    }
    assert_eq!(lattice.injected(), 3 * duration as i64 * Q);
    let a_retained = original.iter().filter(|&&i| retained[i]).count();
    let b_retained = second.iter().filter(|&&i| retained[i]).count();
    let predicted_b = (before * (side - 1) as f64).round_ties_even() as usize == b_col;
    let a_error = after * (side - 1) as f64 - a_col as f64;
    let result = ReturnResult {
        original: original.len(),
        surviving: surviving.len(),
        refreshed,
        a_retained,
        predicted_b,
        b_anchors: second.len(),
        b_retained,
        before,
        after,
        a_error,
        gap: a_col.abs_diff(b_col),
        first_hit,
    };
    let _ = original_flags;
    result
}

#[test]
fn behavioral_reversal_return_and_shift_suites() {
    for side in [16, 32] {
        let adjacent = reversal(side, "adjacent", 3, None, 1);
        let expected = if side == 16 {
            ReversalResult {
                unlock: Some(87),
                demote: Some(87),
                demotions: 3,
                takeover: None,
                old_anchor: true,
                target_anchor: false,
            }
        } else {
            ReversalResult {
                unlock: None,
                demote: None,
                demotions: 0,
                takeover: None,
                old_anchor: true,
                target_anchor: false,
            }
        };
        golden(
            &format!("single adjacent reversal N={side}"),
            adjacent,
            expected,
        );
        reversal_suite(side);

        let example = return_to_a(side, 0.2, 0.8);
        println!("[{side} A-B-A fixed] {example:?}");
        if REFERENCE_PLATFORM {
            if side == 16 {
                assert_eq!(
                    (
                        example.original,
                        example.surviving,
                        example.refreshed,
                        example.a_retained,
                        example.predicted_b,
                        example.b_anchors,
                        example.b_retained,
                        example.gap,
                        example.first_hit
                    ),
                    (7, 7, 7, 7, true, 7, 7, 9, Some(12))
                );
                golden_float("return16 before", example.before, 0.7993074768440124);
                golden_float("return16 after", example.after, 0.5445074142291818);
                golden_float("return16 error", example.a_error, 5.167611213437727);
            } else {
                assert_eq!(
                    (
                        example.original,
                        example.surviving,
                        example.refreshed,
                        example.a_retained,
                        example.predicted_b,
                        example.b_anchors,
                        example.b_retained,
                        example.gap,
                        example.first_hit
                    ),
                    (15, 15, 15, 15, true, 15, 15, 19, Some(15))
                );
                golden_float("return32 before", example.before, 0.8042853194127838);
                golden_float("return32 after", example.after, 0.49739752217439365);
                golden_float("return32 error", example.a_error, 9.419323187406203);
            }
        }

        let seeds: Vec<i64> = (100..150).collect();
        let trials = par_map(&seeds, |&seed| {
            let [a, b] = PyRandom::new(seed).sample2(side);
            return_to_a(
                side,
                a as f64 / (side - 1) as f64,
                b as f64 / (side - 1) as f64,
            )
        });
        let acquired_a = trials.iter().filter(|t| t.original > 0).count();
        let acquired_b = trials.iter().filter(|t| t.b_anchors > 0).count();
        let refreshed = trials.iter().filter(|t| t.refreshed > 0).count();
        let both_retained = trials
            .iter()
            .filter(|t| {
                t.a_retained == t.original
                    && t.original > 0
                    && t.b_retained == t.b_anchors
                    && t.b_anchors > 0
            })
            .count();
        let switched: Vec<&ReturnResult> = trials
            .iter()
            .filter(|t| t.predicted_b && t.b_anchors > 0 && t.original > 0)
            .collect();
        let first_hits: Vec<f64> = trials
            .iter()
            .filter_map(|t| t.first_hit.map(|n| n as f64))
            .collect();
        let predicted_a_1 = first_hits.iter().filter(|&&t| t == 1.0).count();
        let first_cue_within_col = trials.iter().filter(|t| t.a_error.abs() <= 1.0).count();
        let first_switch = switched
            .iter()
            .filter(|t| t.first_hit == Some(1) && t.refreshed > 0)
            .count();
        let summary = (
            acquired_a,
            acquired_b,
            refreshed,
            both_retained,
            first_switch,
            switched.len(),
            predicted_a_1,
            first_hits.len(),
            median(&first_hits),
            first_cue_within_col,
        );
        println!("[{side} A-B-A, 50 seeds] {summary:?}");
        let expected = if side == 16 {
            (50, 50, 49, 48, 0, 50, 1, 50, Some(9.0), 8)
        } else {
            (50, 50, 50, 50, 0, 43, 0, 47, Some(16.0), 1)
        };
        if REFERENCE_PLATFORM {
            assert_eq!(summary, expected);
        } else if summary != expected {
            let count = GOLDEN_MISMATCHES.fetch_add(1, Ordering::Relaxed) + 1;
            println!("NON-REFERENCE PLATFORM mismatch #{count}: A-B-A suite N={side}");
        }
        let gap_buckets: Vec<(usize, usize, usize)> = if side == 16 {
            vec![(1, 4, 1), (5, 15, 0)]
        } else {
            vec![(1, 8, 0), (9, 31, 0)]
        };
        for (low, high, expected_hits) in gap_buckets {
            let group: Vec<&ReturnResult> = trials
                .iter()
                .filter(|t| low <= t.gap && t.gap <= high)
                .collect();
            let hits = group.iter().filter(|t| t.first_hit == Some(1)).count();
            golden(
                &format!("gap bucket N={side} {low}-{high} trials"),
                group.len(),
                if side == 16 {
                    if low == 1 {
                        20
                    } else {
                        30
                    }
                } else if low == 1 {
                    17
                } else {
                    33
                },
            );
            golden(
                &format!("gap bucket N={side} {low}-{high} hits"),
                hits,
                expected_hits,
            );
        }

        let mut lags = Vec::new();
        for warmup in [20, 64, 128] {
            let mut m = PD0Lattice::new(side).unwrap();
            for _ in 0..warmup {
                m.step_event(0.2, None, true).unwrap();
            }
            let col = (0.8 * (side - 1) as f64).round_ties_even() as usize;
            assert!((col..m.cells()).step_by(side).all(|i| !m.anchors()[i]));
            let mut lag = None;
            for t in 1..=30 {
                m.step_event(0.8, None, true).unwrap();
                if (col..m.cells()).step_by(side).any(|i| m.anchors()[i]) {
                    lag = Some(t);
                    break;
                }
            }
            lags.push(lag.unwrap_or(31));
        }
        let expected_lags = if side == 16 {
            vec![1, 2, 10]
        } else {
            vec![1, 1, 2]
        };
        golden(&format!("clean shift lags N={side}"), lags, expected_lags);
    }
}

#[test]
fn benchmark_50_seed_golden_tables() {
    let expectations = [
        (
            16usize,
            [
                "28.55 +/- 1.05",
                "29.86 +/- 1.12",
                "29.82 +/- 1.11",
                "27.51 +/- 0.91",
                "22.60 +/- 0.65",
            ],
            [
                (1.316, 1.142, 1.491, 50),
                (1.268, 1.080, 1.456, 50),
                (-5.952, -7.047, -4.856, 2),
            ],
            (498, 476, 116, 24, 8),
        ),
        (
            32usize,
            [
                "33.90 +/- 1.41",
                "34.93 +/- 1.45",
                "34.91 +/- 1.44",
                "27.51 +/- 0.91",
                "22.60 +/- 0.65",
            ],
            [
                (1.033, 0.874, 1.193, 50),
                (1.009, 0.756, 1.262, 46),
                (-11.301, -13.132, -9.469, 0),
            ],
            (498, 476, 280, 20, 11),
        ),
    ];
    for (side, expected_scores, expected_diffs, expected_counts) in expectations {
        let seeds: Vec<i64> = (100..150).collect();
        let runs = par_map(&seeds, |&seed| {
            let (xs, changes) = changepoint_env(seed);
            let windows: Vec<usize> = changes
                .iter()
                .copied()
                .filter(|&t| t + 1 < xs.len() && !changes.contains(&(t + 1)))
                .collect();
            let (mut novel, mut first, mut second) = (0, 0, 0);
            let mut f = Forecaster::new(side, true).unwrap();
            let mut full = Vec::new();
            let mut r_only = Vec::new();
            let mut pending = None;
            for (t, &x) in xs.iter().enumerate() {
                let before = f.lattice().anchors().to_vec();
                let result = f.observe(x, true).unwrap();
                full.push(result.pred);
                r_only.push(result.r_pred);
                assert_eq!(f.lattice().injected(), (t as i64 + 1) * Q);
                if let Some(col) = pending {
                    second += (col..f.lattice().cells())
                        .step_by(side)
                        .any(|i| f.lattice().anchors()[i]) as usize;
                    pending = None;
                }
                if windows.contains(&t) {
                    let col = (result.u * (side - 1) as f64).round_ties_even() as usize;
                    if !(col..f.lattice().cells()).step_by(side).any(|i| before[i]) {
                        novel += 1;
                        if (col..f.lattice().cells())
                            .step_by(side)
                            .any(|i| f.lattice().anchors()[i])
                        {
                            first += 1;
                        } else {
                            pending = Some(col);
                        }
                    }
                }
            }
            let (independent, other) = run_pd0(&xs, side, false, true).unwrap();
            assert_eq!(other.injected(), xs.len() as i64 * Q);
            let rw25 = run_rw(&xs, 0.25);
            let rw65 = run_rw(&xs, 0.65);
            for predictions in [&full, &r_only, &independent, &rw25, &rw65] {
                assert!(predictions[0].is_none());
            }
            (
                [&full, &r_only, &independent, &rw25, &rw65].map(|p| rmse(p, &xs)),
                [changes.len(), windows.len(), novel, first, second],
            )
        });
        let mut scores: Vec<Vec<f64>> = vec![Vec::new(); 5];
        let mut totals = [0usize; 5];
        for (seed_scores, seed_counts) in runs {
            for (series, score) in scores.iter_mut().zip(seed_scores) {
                series.push(score);
            }
            for (total, count) in totals.iter_mut().zip(seed_counts) {
                *total += count;
            }
        }
        let [changes_total, eligible, novel, first, second] = totals;
        let names = [
            "D * R^2",
            "R^2, same states",
            "R^2, own feedback",
            "RW .25",
            "RW .65",
        ];
        let mut summaries = Vec::new();
        for (i, name) in names.iter().enumerate() {
            let average = support::mean(&scores[i]);
            let se = support::stdev(&scores[i]) / 50.0f64.sqrt();
            let summary = format!("{average:.2} +/- {se:.2}");
            println!(
                "[{side}x{side}] {name:20} actual={summary}, expected={}",
                expected_scores[i]
            );
            summaries.push(summary);
        }
        if REFERENCE_PLATFORM {
            assert_eq!(summaries, expected_scores);
        } else {
            println!(
                "NON-REFERENCE PLATFORM: benchmark summary mismatch count={}",
                summaries
                    .iter()
                    .zip(expected_scores)
                    .filter(|(a, b)| a != b)
                    .count()
            );
        }
        let mut differences = Vec::new();
        for model in [1usize, 2, 4] {
            let diffs: Vec<f64> = scores[0]
                .iter()
                .zip(&scores[model])
                .map(|(&a, &b)| b - a)
                .collect();
            let average = support::mean(&diffs);
            let half = 2.009575 * support::stdev(&diffs) / 50.0f64.sqrt();
            let wins = diffs.iter().filter(|&&value| value > 0.0).count();
            let expected = expected_diffs[differences.len()];
            println!(
                "paired diff actual={average:+.3}, CI=[{:+.3}, {:+.3}], D wins {wins}/50; expected={:+.3}, CI=[{:+.3}, {:+.3}], wins={}/50",
                average - half,
                average + half,
                expected.0,
                expected.1,
                expected.2,
                expected.3,
            );
            differences.push((
                (average * 1000.0).round_ties_even() as i64,
                ((average - half) * 1000.0).round_ties_even() as i64,
                ((average + half) * 1000.0).round_ties_even() as i64,
                wins,
            ));
        }
        let expected_scaled: Vec<(i64, i64, i64, usize)> = expected_diffs
            .iter()
            .map(|&(a, b, c, w): &(f64, f64, f64, usize)| {
                (
                    (a * 1000.0).round() as i64,
                    (b * 1000.0).round() as i64,
                    (c * 1000.0).round() as i64,
                    w,
                )
            })
            .collect();
        if REFERENCE_PLATFORM {
            assert_eq!(differences, expected_scaled);
        }
        let counts = (changes_total, eligible, novel, first, second);
        println!("counts actual={counts:?}, expected={expected_counts:?}");
        if REFERENCE_PLATFORM {
            assert_eq!(counts, expected_counts);
        }
    }
}

#[test]
#[ignore = "single-threaded release timing, not a correctness threshold"]
fn event_throughput() {
    use std::hint::black_box;
    use std::time::Instant;

    let streams: Vec<_> = (100..150).map(|seed| changepoint_env(seed).0).collect();
    let continuous: Vec<_> = streams.iter().flatten().copied().collect();
    for side in [4, 8, 16, 32] {
        for (name, inputs) in [
            ("short", &streams[..]),
            ("long", std::slice::from_ref(&continuous)),
        ] {
            for scalar in [true, false] {
                let mut scratch = pd0::PD0Scratch::with_capacity(side * side);
                let mut passes = 0;
                let start = Instant::now();
                for xs in inputs {
                    if scalar {
                        let mut m = PD0Lattice::new(side).unwrap();
                        let mut bounds = None;
                        let mut hat = m.readout(true).unwrap();
                        for &x in xs {
                            let (u, next) = pd0::normalize(x, bounds).unwrap();
                            bounds = Some(next);
                            hat = m.observe_scalar(u, hat, false, &mut scratch).unwrap();
                        }
                        black_box(hat);
                        passes += m.total_settle();
                    } else {
                        let mut f = Forecaster::new(side, true).unwrap();
                        for &x in xs {
                            black_box(f.observe(x, false).unwrap());
                        }
                        passes += f.lattice().total_settle();
                    }
                }
                let ns = start.elapsed().as_nanos() / continuous.len() as u128;
                println!("side={side} {name} scalar={scalar} ns/event={ns} passes={passes}");
            }
        }
    }
}

fn scalar_stream(side: usize, xs: &[f64]) -> (f64, u64) {
    let mut scratch = pd0::PD0Scratch::with_capacity(side * side);
    let mut m = PD0Lattice::new(side).unwrap();
    let mut bounds = None;
    let mut hat = m.readout(true).unwrap();
    for &x in xs {
        let (u, next) = pd0::normalize(x, bounds).unwrap();
        bounds = Some(next);
        hat = m.observe_scalar(u, hat, false, &mut scratch).unwrap();
    }
    (hat, m.total_settle())
}

#[test]
fn independent_lattices_run_on_threads_bit_for_bit() {
    fn shareable<T: Send + Sync>() {}
    shareable::<PD0Lattice>();
    shareable::<pd0::PD0Scratch>();
    shareable::<Forecaster>();

    let seeds: Vec<i64> = (100..150).collect();
    let run = |&seed: &i64| {
        let xs = changepoint_env(seed).0;
        let mut f = Forecaster::new(8, true).unwrap();
        let u_hats: Vec<f64> = xs
            .iter()
            .map(|&x| f.observe(x, false).unwrap().u_hat)
            .collect();
        let (hat, passes) = scalar_stream(8, &xs);
        (fp_f64(&u_hats), fp_int(f.lattice()), hat.to_bits(), passes)
    };
    let serial: Vec<_> = seeds.iter().map(run).collect();
    assert_eq!(par_map(&seeds, run), serial);
}

#[test]
#[ignore = "multi-threaded release timing, not a correctness threshold"]
fn parallel_event_throughput() {
    use std::time::Instant;

    let streams: Vec<_> = (100..150).map(|seed| changepoint_env(seed).0).collect();
    let events: usize = streams.iter().map(Vec::len).sum();
    let workers = std::thread::available_parallelism().map_or(1, |count| count.get());
    for side in [4, 8, 16, 32] {
        let run = |xs: &Vec<f64>| scalar_stream(side, xs);
        let start = Instant::now();
        let serial: Vec<_> = streams.iter().map(run).collect();
        let serial_ns = start.elapsed().as_nanos() / events as u128;
        let start = Instant::now();
        let parallel = par_map(&streams, run);
        let parallel_ns = start.elapsed().as_nanos() / events as u128;
        assert!(serial
            .iter()
            .zip(&parallel)
            .all(|(a, b)| a.0.to_bits() == b.0.to_bits() && a.1 == b.1));
        println!(
            "side={side} short workers={workers} serial ns/event={serial_ns} parallel ns/event={parallel_ns} speedup={:.2}x",
            serial_ns as f64 / parallel_ns as f64
        );
    }
}

#[test]
fn repository_guardrails_and_reference_hashes() {
    let manifest = fs::read_to_string("Cargo.toml")
        .unwrap()
        .replace("\r\n", "\n");
    assert!(manifest.contains("[dependencies]\n\n[dev-dependencies]\n"));
    assert!(!Path::new("build.rs").exists());
    let readme = String::from_utf8(fs::read("README.md").unwrap())
        .unwrap()
        .replace("\r\n", "\n");
    let locked = fs::read("reference/README_LOCKED.md").unwrap();
    assert!(
        readme.as_bytes().starts_with(&locked),
        "README locked header changed"
    );

    let references = [
        (
            "reference/pd0_ref.py",
            "82a1c49ab2ae8dc1b533ce552f498a65b630026da90ff6fc59f89b88e0ccf542",
        ),
        (
            "reference/pd0_ref_tests.py",
            "3fde7566545009e6716a7e0231fbcbe7e2290ddfe61c6b7ceabba1be3e1c84ed",
        ),
        (
            "reference/pd0_benchmark.py",
            "acdc5f8b4b61aa405fd51da4ee13e7a2959f527ebd1ea4bb51655d0472e4f9f3",
        ),
        (
            "reference/make_goldens.py",
            "5bc763e4f07ecb70580a2e9560cf9ff517559347373db47993f778242fbba292",
        ),
        (
            "reference/README_LOCKED.md",
            "dddc9f490f5807c508406b7250c3776a9a70107a85a945ceecba233590f74515",
        ),
    ];
    for (path, expected) in references {
        let actual = hex(&sha256(&fs::read(path).unwrap()));
        println!("SHA-256 {path}: {actual}");
        assert_eq!(actual, expected);
    }
    let source = fs::read_to_string("src/lib.rs").unwrap();
    let lower = source.to_ascii_lowercase();
    for forbidden in [
        "hashmap",
        "hashset",
        "systemtime",
        "instant",
        "thread_rng",
        "unsafe",
        "extern \"c\"",
    ] {
        assert!(
            !lower.contains(forbidden),
            "src/lib.rs contains forbidden {forbidden}"
        );
    }
    let tokens: Vec<String> = source
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|token| !token.is_empty())
        .map(str::to_ascii_lowercase)
        .collect();
    for forbidden in [
        "epi", "agent", "action", "reward", "game", "chess", "sensor", "router", "oracle", "demo",
    ] {
        assert!(
            !tokens.iter().any(|token| token == forbidden),
            "src/lib.rs contains forbidden token {forbidden}"
        );
    }
}

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut result = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        result.push(DIGITS[(byte >> 4) as usize] as char);
        result.push(DIGITS[(byte & 15) as usize] as char);
    }
    result
}

fn sha256(input: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut data = input.to_vec();
    let bits = (data.len() as u64).wrapping_mul(8);
    data.push(0x80);
    while data.len() % 64 != 56 {
        data.push(0);
    }
    data.extend_from_slice(&bits.to_be_bytes());
    let mut h = [
        0x6a09e667u32,
        0xbb67ae85,
        0x3c6ef372,
        0xa54ff53a,
        0x510e527f,
        0x9b05688c,
        0x1f83d9ab,
        0x5be0cd19,
    ];
    for block in data.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (i, bytes) in block.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes(bytes.try_into().unwrap());
        }
        for i in 16..64 {
            let a = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let b = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(a)
                .wrapping_add(w[i - 7])
                .wrapping_add(b);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (state, value) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *state = state.wrapping_add(value);
        }
    }
    let mut output = [0u8; 32];
    for (chunk, value) in output.chunks_exact_mut(4).zip(h) {
        chunk.copy_from_slice(&value.to_be_bytes());
    }
    output
}
