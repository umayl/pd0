use std::fmt;

pub const Q: i64 = 1 << 30;
pub const BETA_C: f64 = 0.122;
pub const GAMMA: f64 = 2.0;
pub const EPS: f64 = 0.05;
pub const SIGMA_S: f64 = 1.0 / 16.0;

#[derive(Debug, Clone, PartialEq)]
pub enum Pd0Error {
    InvalidSide(usize),
    OutOfRange { u: f64, u_hat: f64 },
    NonFinite(f64),
    NoReceptivity,
    Invariant(&'static str),
}

impl fmt::Display for Pd0Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSide(side) => write!(f, "invalid lattice side: {side}"),
            Self::OutOfRange { u, u_hat } => {
                write!(f, "u ({u}) and u_hat ({u_hat}) must be in [0, 1]")
            }
            Self::NonFinite(x) => write!(f, "observation is not finite: {x}"),
            Self::NoReceptivity => write!(f, "no receptivity on the readout support"),
            Self::Invariant(message) => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for Pd0Error {}

/// Temporary settling buffers, reusable across independent lattices and sizes.
#[derive(Debug, Clone, Default)]
pub struct PD0Scratch {
    snapshot: Vec<i64>,
    incoming: Vec<i64>,
}

impl PD0Scratch {
    pub fn with_capacity(cells: usize) -> Self {
        Self {
            snapshot: Vec::with_capacity(cells),
            incoming: Vec::with_capacity(cells),
        }
    }

    pub fn allocated_bytes(&self) -> usize {
        (self.snapshot.capacity() + self.incoming.capacity()) * std::mem::size_of::<i64>()
    }
}

#[derive(Debug, Clone)]
pub struct PD0Lattice {
    side: usize,
    mu: Vec<f64>,
    /// Neighbor indices of every cell, concatenated in cell order.
    nbrs: Vec<usize>,
    /// `nbrs[nbr_start[i]..nbr_start[i + 1]]` are the neighbors of cell `i`.
    nbr_start: Vec<usize>,
    d: Vec<i64>,
    r: Vec<f64>,
    anchor: Vec<bool>,
    pi: Vec<i64>,
    s: Vec<f64>,
    unlocked: Vec<bool>,
    reservoir: i64,
    injected: i64,
    last_settle: u32,
    total_settle: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateBytes {
    pub learned: usize,
    pub persistent: usize,
    pub transient: usize,
    pub geometry: usize,
}

impl PD0Lattice {
    pub fn new(side: usize) -> Result<Self, Pd0Error> {
        if side < 2 {
            return Err(Pd0Error::InvalidSide(side));
        }
        let n = side * side;
        let mu = (0..n)
            .map(|i| (i % side) as f64 / (side - 1) as f64)
            .collect();
        let mut nbrs = Vec::with_capacity(4 * n);
        let mut nbr_start = Vec::with_capacity(n + 1);
        for i in 0..n {
            let (row, col) = (i / side, i % side);
            nbr_start.push(nbrs.len());
            if row > 0 {
                nbrs.push((row - 1) * side + col);
            }
            if row + 1 < side {
                nbrs.push((row + 1) * side + col);
            }
            if col > 0 {
                nbrs.push(row * side + col - 1);
            }
            if col + 1 < side {
                nbrs.push(row * side + col + 1);
            }
        }
        nbr_start.push(nbrs.len());
        Ok(Self {
            side,
            mu,
            nbrs,
            nbr_start,
            d: vec![0; n],
            r: vec![1.0 / n as f64; n],
            anchor: vec![false; n],
            pi: vec![0; n],
            s: vec![0.0; n],
            unlocked: vec![false; n],
            reservoir: 0,
            injected: 0,
            last_settle: 0,
            total_settle: 0,
        })
    }

    pub fn side(&self) -> usize {
        self.side
    }
    pub fn cells(&self) -> usize {
        self.d.len()
    }
    pub fn mu(&self) -> &[f64] {
        &self.mu
    }
    pub fn neighbors(&self, i: usize) -> &[usize] {
        &self.nbrs[self.nbr_start[i]..self.nbr_start[i + 1]]
    }
    pub fn d(&self) -> &[i64] {
        &self.d
    }
    pub fn r(&self) -> &[f64] {
        &self.r
    }
    pub fn anchors(&self) -> &[bool] {
        &self.anchor
    }
    pub fn pressure(&self) -> &[i64] {
        &self.pi
    }
    pub fn sensory(&self) -> &[f64] {
        &self.s
    }
    pub fn unlocked(&self) -> &[bool] {
        &self.unlocked
    }
    pub fn reservoir(&self) -> i64 {
        self.reservoir
    }
    /// Cumulative injected quanta; the `i64` counter overflows after about 8.6 billion events.
    pub fn injected(&self) -> i64 {
        self.injected
    }
    pub fn anchor_count(&self) -> usize {
        self.anchor.iter().filter(|&&value| value).count()
    }
    pub fn last_settle(&self) -> u32 {
        self.last_settle
    }
    pub fn total_settle(&self) -> u64 {
        self.total_settle
    }

    pub fn stimulus(&self, u: f64) -> Vec<f64> {
        let s2 = 2.0 * SIGMA_S * SIGMA_S;
        // `mu` depends only on the column, so one row determines every cell.
        let row: Vec<f64> = self.mu[..self.side]
            .iter()
            .map(|&m| {
                let d = u - m;
                (-(d * d) / s2).exp()
            })
            .collect();
        (0..self.cells()).map(|i| row[i % self.side]).collect()
    }

    pub fn defends(&self, i: usize, j: usize) -> bool {
        self.anchor[i] && !(self.unlocked[i] && self.s[j] > self.s[i])
    }

    pub fn readout(&self, use_d: bool) -> Result<f64, Pd0Error> {
        let structural = use_d && self.d.iter().any(|&value| value != 0);
        let support: Vec<usize> = (0..self.cells())
            .filter(|&i| !structural || self.d[i] != 0)
            .collect();
        let scale = self.readout_scale(&support)?;
        let squares: Vec<f64> = support
            .iter()
            .map(|&i| {
                let q = self.r[i] / scale;
                q * q
            })
            .collect();
        Ok(self.weighted_mean(&support, structural, &squares))
    }

    /// `(readout(true), readout(false))`; when both supports share a scale, the
    /// squared receptivities are computed once.
    fn readouts(&self) -> (Result<f64, Pd0Error>, Result<f64, Pd0Error>) {
        if self.d.iter().all(|&value| value == 0) {
            let value = self.readout(false);
            return (value.clone(), value);
        }
        let all: Vec<usize> = (0..self.cells()).collect();
        let occupied: Vec<usize> = all.iter().copied().filter(|&i| self.d[i] != 0).collect();
        match (self.readout_scale(&occupied), self.readout_scale(&all)) {
            (Ok(occupied_scale), Ok(scale)) if occupied_scale == scale => {
                let squares: Vec<f64> = self
                    .r
                    .iter()
                    .map(|&r| {
                        let q = r / scale;
                        q * q
                    })
                    .collect();
                let picked: Vec<f64> = occupied.iter().map(|&i| squares[i]).collect();
                (
                    Ok(self.weighted_mean(&occupied, true, &picked)),
                    Ok(self.weighted_mean(&all, false, &squares)),
                )
            }
            _ => (self.readout(true), self.readout(false)),
        }
    }

    fn readout_scale(&self, support: &[usize]) -> Result<f64, Pd0Error> {
        let mut scale = self.r[support[0]];
        for &i in &support[1..] {
            if self.r[i] > scale {
                scale = self.r[i];
            }
        }
        if scale == 0.0 {
            return Err(Pd0Error::NoReceptivity);
        }
        Ok(scale)
    }

    fn weighted_mean(&self, support: &[usize], structural: bool, squares: &[f64]) -> f64 {
        let weights: Vec<f64> = support
            .iter()
            .zip(squares)
            .map(|(&i, &square)| {
                let mass = if structural { self.d[i] as f64 } else { 1.0 };
                mass * square
            })
            .collect();
        let coords = numeric::fsum_terms(weights.len(), |k| weights[k] * self.mu[support[k]]);
        coords / numeric::fsum_terms(weights.len(), |k| weights[k])
    }

    pub fn step_event(&mut self, u: f64, u_hat: Option<f64>, check: bool) -> Result<(), Pd0Error> {
        internals::step_event_observed(self, u, u_hat, check, &mut |_| {})
    }

    /// Step a normalized input with its pre-event prediction and return the next
    /// structural prediction. No hit diagnostics or receptivity-only forecast.
    pub fn observe_scalar(
        &mut self,
        u: f64,
        u_hat: f64,
        check: bool,
        scratch: &mut PD0Scratch,
    ) -> Result<f64, Pd0Error> {
        let sensory = self.stimulus(u);
        internals::step_with_stimulus(self, u, u_hat, sensory, check, &mut |_| {}, scratch)?;
        self.readout(true)
    }

    pub fn check(&self, settled: bool) -> Result<(), Pd0Error> {
        let mass: i64 = self.d.iter().copied().sum();
        if mass + self.reservoir != self.injected {
            return Err(Pd0Error::Invariant("mass not conserved"));
        }
        if self.reservoir < 0 {
            return Err(Pd0Error::Invariant("invalid reservoir"));
        }
        if self.d.iter().any(|&value| !(0..=Q).contains(&value)) {
            return Err(Pd0Error::Invariant("invalid D"));
        }
        if self.pi.iter().any(|&value| value < 0) {
            return Err(Pd0Error::Invariant("invalid pressure"));
        }
        if self.anchor_count() > self.cells().div_ceil(2) {
            return Err(Pd0Error::Invariant("anchor cap exceeded"));
        }
        for i in 0..self.cells() {
            if self.anchor[i] {
                if self.neighbors(i).iter().any(|&j| self.anchor[j]) {
                    return Err(Pd0Error::Invariant("adjacent anchors"));
                }
                if settled {
                    if self.d[i] != Q {
                        return Err(Pd0Error::Invariant("unsaturated anchor"));
                    }
                    if self
                        .neighbors(i)
                        .iter()
                        .any(|&j| self.defends(i, j) && self.d[j] != 0)
                    {
                        return Err(Pd0Error::Invariant("occupied moat"));
                    }
                }
            }
        }
        Ok(())
    }

    pub fn state_bytes(&self) -> StateBytes {
        let learned = self.cells() * (std::mem::size_of::<i64>() + std::mem::size_of::<f64>());
        let persistent = learned
            + self.cells() * (std::mem::size_of::<i64>() + 2 * std::mem::size_of::<bool>())
            + 2 * std::mem::size_of::<i64>()
            + std::mem::size_of::<u32>()
            + std::mem::size_of::<u64>();
        let transient = self.cells() * std::mem::size_of::<f64>();
        let geometry = self.cells() * std::mem::size_of::<f64>()
            + self.nbrs.len() * std::mem::size_of::<usize>();
        StateBytes {
            learned,
            persistent,
            transient,
            geometry,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Forecaster {
    lattice: PD0Lattice,
    use_d: bool,
    low: Option<f64>,
    high: Option<f64>,
    /// `lattice.readout(use_d)` of the current state, computed once after each event.
    next_u_hat: Option<f64>,
    /// `lattice.readout(false)` of the current state, kept only when `use_d` is set.
    next_r_only: Option<f64>,
}

/// The prediction and diagnostics for one observed or previewed input.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Observation {
    /// Prediction in the input's original units, computed before processing it.
    pub pred: Option<f64>,
    /// Receptivity-only prediction in original units, when structural readout is enabled.
    pub r_pred: Option<f64>,
    /// Normalized pre-observation prediction.
    pub u_hat: f64,
    /// Normalized input actually processed by the lattice.
    pub u: f64,
    /// Number of settle passes for this event.
    pub k: u32,
    /// Change in mass held by cells during this event.
    pub energy_delta: i64,
    /// Change in reservoir mass during this event.
    pub reservoir_delta: i64,
    /// Whether a highest-stimulus cell contains an anchor before the event.
    pub anchor_hit: bool,
    /// Whether a highest-stimulus cell is defended by an anchor before the event.
    pub moat_hit: bool,
}

/// Backwards-compatible name for [`Observation`].
pub type Forecast = Observation;

/// Extend running bounds using the same strict comparisons as `Forecaster`.
/// Returns the normalized input and updated bounds, in that order.
pub fn normalize(x: f64, bounds: Option<(f64, f64)>) -> Result<(f64, (f64, f64)), Pd0Error> {
    if !x.is_finite() {
        return Err(Pd0Error::NonFinite(x));
    }
    let (mut low, mut high) = bounds.unwrap_or((x, x));
    if !(low.is_finite() && high.is_finite() && low <= high) {
        return Err(Pd0Error::Invariant("invalid normalization bounds"));
    }
    if x < low {
        low = x;
    }
    if x > high {
        high = x;
    }
    let u = if high > low {
        (x - low) / (high - low)
    } else {
        0.5
    };
    Ok((u, (low, high)))
}

impl Forecaster {
    pub fn new(side: usize, use_d: bool) -> Result<Self, Pd0Error> {
        Ok(Self {
            lattice: PD0Lattice::new(side)?,
            use_d,
            low: None,
            high: None,
            next_u_hat: None,
            next_r_only: None,
        })
    }

    fn u_hat(&self) -> Result<f64, Pd0Error> {
        match self.next_u_hat {
            Some(u_hat) => Ok(u_hat),
            None => self.lattice.readout(self.use_d),
        }
    }

    pub fn forecast(&self) -> Result<Option<f64>, Pd0Error> {
        match (self.low, self.high) {
            (Some(low), Some(high)) => Ok(Some(low + self.u_hat()? * (high - low))),
            _ => Ok(None),
        }
    }

    fn input_hits(&self, stimulus: &[f64]) -> (bool, bool) {
        let mut peak = stimulus[0];
        for &value in &stimulus[1..] {
            if value > peak {
                peak = value;
            }
        }

        let mut anchor_hit = false;
        let mut moat_hit = false;
        for (j, &value) in stimulus.iter().enumerate() {
            if value != peak {
                continue;
            }
            anchor_hit |= self.lattice.anchor[j];
            moat_hit |= self.lattice.neighbors(j).iter().any(|&i| {
                self.lattice.anchor[i] && !(self.lattice.unlocked[i] && stimulus[j] > stimulus[i])
            });
        }
        (anchor_hit, moat_hit)
    }

    pub fn peek(&self, x: f64, check: bool) -> Result<Observation, Pd0Error> {
        let mut simulation = self.clone();
        simulation.advance(x, check, false)
    }

    pub fn observe(&mut self, x: f64, check: bool) -> Result<Observation, Pd0Error> {
        self.advance(x, check, true)
    }

    fn advance(&mut self, x: f64, check: bool, cache: bool) -> Result<Observation, Pd0Error> {
        let (u, (low, high)) = normalize(x, self.bounds())?;
        let u_hat = self.u_hat()?;
        self.next_u_hat = None;
        let r_only = match (self.use_d, self.next_r_only.take()) {
            (true, Some(r_only)) => r_only,
            (true, None) => self.lattice.readout(false)?,
            (false, _) => u_hat,
        };
        let pred = match (self.low, self.high) {
            (Some(low), Some(high)) => Some(low + u_hat * (high - low)),
            _ => None,
        };
        let r_pred = match (self.low, self.high) {
            (Some(low), Some(high)) => Some(low + r_only * (high - low)),
            _ => None,
        };
        self.low = Some(low);
        self.high = Some(high);
        let sensory = self.lattice.stimulus(u);
        let (anchor_hit, moat_hit) = self.input_hits(&sensory);
        let energy_before: i64 = self.lattice.d.iter().sum();
        let reservoir_before = self.lattice.reservoir;
        internals::step_with_stimulus(
            &mut self.lattice,
            u,
            u_hat,
            sensory,
            check,
            &mut |_| {},
            &mut PD0Scratch::default(),
        )?;
        let energy_after: i64 = self.lattice.d.iter().sum();
        if cache {
            if self.use_d {
                let (u_hat, r_only) = self.lattice.readouts();
                self.next_u_hat = u_hat.ok();
                self.next_r_only = r_only.ok();
            } else {
                self.next_u_hat = self.lattice.readout(false).ok();
            }
        }
        Ok(Observation {
            pred,
            r_pred,
            u_hat,
            u,
            k: self.lattice.last_settle,
            energy_delta: energy_after - energy_before,
            reservoir_delta: self.lattice.reservoir - reservoir_before,
            anchor_hit,
            moat_hit,
        })
    }

    pub fn lattice(&self) -> &PD0Lattice {
        &self.lattice
    }
    pub fn bounds(&self) -> Option<(f64, f64)> {
        Some((self.low?, self.high?))
    }
    pub fn use_d(&self) -> bool {
        self.use_d
    }
}

pub fn run_pd0(
    xs: &[f64],
    side: usize,
    use_d: bool,
    check: bool,
) -> Result<(Vec<Option<f64>>, PD0Lattice), Pd0Error> {
    let mut forecaster = Forecaster::new(side, use_d)?;
    let mut preds = Vec::with_capacity(xs.len());
    for &x in xs {
        preds.push(forecaster.observe(x, check)?.pred);
    }
    Ok((preds, forecaster.lattice))
}

pub mod numeric {
    pub fn allocate_int(total: i64, weights: &[i64]) -> Vec<i64> {
        let sum: i128 = weights.iter().map(|&value| value as i128).sum();
        if total <= 0 || sum <= 0 {
            return vec![0; weights.len()];
        }
        let mut base = Vec::with_capacity(weights.len());
        let mut fractions = Vec::with_capacity(weights.len());
        for &weight in weights {
            let product = total as i128 * weight as i128;
            base.push((product / sum) as i64);
            fractions.push(product % sum);
        }
        adjust(total, &mut base, fractions, |a, b| a.cmp(b));
        base
    }

    /// Writes `allocate_int(total, weights)` into `out`, without allocating
    /// when there are at most four weights and none is negative.
    pub fn allocate_int_into(total: i64, weights: &[i64], out: &mut [i64]) {
        assert_eq!(weights.len(), out.len());
        let sum: i128 = weights.iter().map(|&value| value as i128).sum();
        if total <= 0 || sum <= 0 {
            out.fill(0);
            return;
        }
        let product = |i: usize| total as i128 * weights[i] as i128;
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = (product(i) / sum) as i64;
        }
        let remainder = total - out.iter().sum::<i64>();
        let n = out.len();
        if remainder < 0 || n > 4 {
            adjust(
                total,
                out,
                (0..n).map(|i| product(i) % sum).collect(),
                |a, b| a.cmp(b),
            );
            return;
        }
        // As in `adjust`: an entry gains one unit when fewer than `remainder`
        // entries precede it by larger fraction, then lower index.
        let mut fractions = [0i128; 4];
        for (i, fraction) in fractions[..n].iter_mut().enumerate() {
            *fraction = product(i) % sum;
        }
        for i in 0..n {
            let ahead = (0..n)
                .filter(|&k| fractions[k] > fractions[i] || (fractions[k] == fractions[i] && k < i))
                .count();
            if (ahead as i64) < remainder {
                out[i] += 1;
            }
        }
    }

    pub fn allocate_f64(total: i64, weights: &[f64]) -> Vec<i64> {
        let sum = weights.iter().fold(0.0, |acc, &value| acc + value);
        if total <= 0 || sum <= 0.0 {
            return vec![0; weights.len()];
        }
        let mut base = Vec::with_capacity(weights.len());
        let mut fractions = Vec::with_capacity(weights.len());
        for &weight in weights {
            let value = total as f64 * weight / sum;
            let integer = value as i64;
            base.push(integer);
            fractions.push(value - integer as f64);
        }
        let remainder = total - base.iter().sum::<i64>();
        if remainder >= 0 {
            // Only membership in the first `remainder` places matters, and the
            // index tie-break makes the order strict, so selection matches a full sort.
            let take = (remainder as usize).min(weights.len());
            if take > 0 && take < weights.len() && fractions.iter().all(|&f| f >= 0.0) {
                // For non-negative floats the bit pattern orders like the value
                // (`+ 0.0` maps -0.0 to 0.0), so the integer keys give the same order.
                let mut keys: Vec<(u64, usize)> = fractions
                    .iter()
                    .enumerate()
                    .map(|(i, &f)| (!(f + 0.0).to_bits(), i))
                    .collect();
                keys.select_nth_unstable(take - 1);
                for &(_, i) in &keys[..take] {
                    base[i] += 1;
                }
                return base;
            }
            let mut order: Vec<usize> = (0..weights.len()).collect();
            if take > 0 && take < order.len() {
                order.select_nth_unstable_by(take - 1, |&a, &b| {
                    fractions[b]
                        .partial_cmp(&fractions[a])
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.cmp(&b))
                });
            }
            for &i in &order[..take] {
                base[i] += 1;
            }
        } else {
            let mut order: Vec<usize> = (0..weights.len()).collect();
            order.sort_by(|&a, &b| base[b].cmp(&base[a]).then_with(|| a.cmp(&b)));
            for &i in order.iter().take((-remainder) as usize) {
                base[i] -= 1;
            }
        }
        base
    }

    fn adjust<T, F>(total: i64, base: &mut [i64], fractions: Vec<T>, compare: F)
    where
        F: Fn(&T, &T) -> std::cmp::Ordering,
    {
        let remainder = total - base.iter().sum::<i64>();
        let mut order: Vec<usize> = (0..base.len()).collect();
        order.sort_by(|&a, &b| compare(&fractions[b], &fractions[a]).then_with(|| a.cmp(&b)));
        if remainder >= 0 {
            for &i in order.iter().take(remainder as usize) {
                base[i] += 1;
            }
        } else {
            order.sort_by(|&a, &b| base[b].cmp(&base[a]).then_with(|| a.cmp(&b)));
            for &i in order.iter().take((-remainder) as usize) {
                base[i] -= 1;
            }
        }
    }

    pub fn fsum<I: IntoIterator<Item = f64>>(values: I) -> f64 {
        let mut partials: Vec<f64> = Vec::new();
        for mut x in values {
            let mut i = 0;
            for j in 0..partials.len() {
                let mut y = partials[j];
                if x.abs() < y.abs() {
                    std::mem::swap(&mut x, &mut y);
                }
                let hi = x + y;
                let lo = y - (hi - x);
                if lo != 0.0 {
                    partials[i] = lo;
                    i += 1;
                }
                x = hi;
            }
            partials.truncate(i);
            if x != 0.0 {
                partials.push(x);
            }
        }
        let mut n = partials.len();
        let mut hi = 0.0;
        if n != 0 {
            n -= 1;
            hi = partials[n];
            let mut lo = 0.0;
            while n > 0 {
                let x = hi;
                n -= 1;
                let y = partials[n];
                hi = x + y;
                let yr = hi - x;
                lo = y - yr;
                if lo != 0.0 {
                    break;
                }
            }
            if n > 0 && ((lo < 0.0 && partials[n - 1] < 0.0) || (lo > 0.0 && partials[n - 1] > 0.0))
            {
                let y = lo * 2.0;
                let x = hi + y;
                let yr = x - hi;
                if y == yr {
                    hi = x;
                }
            }
        }
        hi
    }

    /// Returns `fsum((0..n).map(term))` bit for bit; `term` must be pure.
    ///
    /// A compensated pass (TwoSum with a running error term) is returned only
    /// when its error bound puts the exact sum strictly inside the rounding
    /// interval of its candidate, where every correctly rounded sum, `fsum`
    /// included, gives that candidate. Otherwise this falls back to `fsum`.
    pub fn fsum_terms<F: Fn(usize) -> f64>(n: usize, term: F) -> f64 {
        const UNIT_SQUARED: f64 = 1.0 / (1u128 << 106) as f64;
        const SMALLEST: f64 = 1.0 / (1u128 << 100) as f64 / (1u128 << 100) as f64;
        const LARGEST: f64 = (1u128 << 100) as f64 * (1u128 << 100) as f64;
        if (1..=1 << 20).contains(&n) {
            let (mut s, mut c, mut magnitude) = (0.0f64, 0.0f64, 0.0f64);
            for k in 0..n {
                let x = term(k);
                let t = s + x;
                let z = t - s;
                c += (s - (t - z)) + (x - z);
                s = t;
                magnitude += x.abs();
            }
            // Excludes non-finite terms, overflow, and underflow of the bound below.
            if (SMALLEST..=LARGEST).contains(&magnitude) {
                let r = s + c;
                let z = r - s;
                let d = (s - (r - z)) + (c - z);
                if r != 0.0 {
                    let a = r.abs();
                    let up = f64::from_bits(a.to_bits() + 1) - a;
                    let down = a - f64::from_bits(a.to_bits() - 1);
                    let margin = 0.5 * up.min(down) - d.abs();
                    // |exact - (s + c)| <= n^2 u^2 sum|x| (1 + 1e-6); the factor 4 covers
                    // that slack and the roundings of `bound`, `magnitude`, and `margin`.
                    let bound = 4.0 * n as f64 * n as f64 * UNIT_SQUARED * magnitude;
                    if 2.0 * bound < margin {
                        return r;
                    }
                }
            }
        }
        fsum((0..n).map(term))
    }

    pub fn py_pow(x: f64, y: f64) -> f64 {
        if y == 0.0 {
            return 1.0;
        }
        let odd = y.fract() == 0.0 && (y / 2.0).fract() != 0.0;
        if x == 0.0 {
            return if odd { x } else { 0.0 };
        }
        let (mut value, mut negate) = (x, false);
        if value < 0.0 {
            value = -value;
            negate = odd;
        }
        if value == 1.0 {
            return if negate { -1.0 } else { 1.0 };
        }
        let result = value.powf(std::hint::black_box(y));
        if negate {
            -result
        } else {
            result
        }
    }

    pub fn surprise_bonus(reservoir: i64, surprise: f64) -> i64 {
        if surprise == 0.0 {
            return 0;
        }
        let bits = surprise.to_bits();
        let exponent = ((bits >> 52) & 0x7ff) as i32;
        let fraction = bits & ((1u64 << 52) - 1);
        let (mantissa, power) = if exponent == 0 {
            (fraction as i128, -1074)
        } else {
            ((fraction | (1u64 << 52)) as i128, exponent - 1075)
        };
        if -power >= 127 {
            return 0;
        }
        if power >= 0 {
            return ((reservoir as i128 * mantissa) << power) as i64;
        }
        ((reservoir as i128 * mantissa) >> (-power)) as i64
    }
}

#[doc(hidden)]
pub mod internals {
    use super::{numeric, PD0Lattice, PD0Scratch, Pd0Error, Q};

    pub struct RawMut<'a> {
        pub d: &'a mut [i64],
        pub r: &'a mut [f64],
        pub anchor: &'a mut [bool],
        pub pi: &'a mut [i64],
        pub s: &'a mut [f64],
        pub unlocked: &'a mut [bool],
        pub reservoir: &'a mut i64,
        pub injected: &'a mut i64,
    }

    pub fn raw_mut(m: &mut PD0Lattice) -> RawMut<'_> {
        RawMut {
            d: &mut m.d,
            r: &mut m.r,
            anchor: &mut m.anchor,
            pi: &mut m.pi,
            s: &mut m.s,
            unlocked: &mut m.unlocked,
            reservoir: &mut m.reservoir,
            injected: &mut m.injected,
        }
    }

    pub fn update_pressure(m: &mut PD0Lattice, sensory: &[i64]) -> Vec<bool> {
        let mut blocked = vec![false; m.cells()];
        for i in 0..m.cells() {
            if !m.anchor[i] || m.unlocked[i] {
                continue;
            }
            for &j in m.neighbors(i) {
                blocked[j] = true;
            }
            let mut strongest = i64::MIN;
            for &j in m.neighbors(i) {
                if m.mu[j] != m.mu[i] && sensory[j] > strongest {
                    strongest = sensory[j];
                }
            }
            m.pi[i] = (m.pi[i] + strongest - sensory[i]).max(0);
        }
        blocked
    }

    pub fn inject(m: &mut PD0Lattice, s: &[f64], surprise: f64) -> Vec<i64> {
        let blocked = update_pressure(m, &numeric::allocate_f64(Q, s));
        let mut base = Vec::with_capacity(m.cells());
        let mut winner = None;
        let mut best = 0.0;
        for i in 0..m.cells() {
            let x = m.d[i] as f64 / Q as f64;
            let lift = x + super::EPS * m.r[i];
            let lift = if super::GAMMA == 2.0 {
                lift * lift
            } else {
                numeric::py_pow(lift, super::GAMMA)
            };
            let incident = lift * s[i];
            let w = incident * (1.0 - x * x);
            base.push(if m.anchor[i] && !m.unlocked[i] {
                incident
            } else {
                w
            });
            if w > best && !blocked[i] && !m.anchor[i] {
                winner = Some(i);
                best = w;
            }
        }
        let mut inj = numeric::allocate_f64(Q, &base);
        let mut bonus = 0;
        if let Some(i) = winner {
            bonus = numeric::surprise_bonus(m.reservoir, surprise);
            m.reservoir -= bonus;
            inj[i] += bonus;
        }
        m.injected += Q;
        let mut accepted_sum = 0;
        for i in 0..m.cells() {
            inj[i] = if blocked[i] {
                0
            } else {
                inj[i].min(Q - m.d[i])
            };
            m.d[i] += inj[i];
            accepted_sum += inj[i];
        }
        m.reservoir += Q + bonus - accepted_sum;
        inj
    }

    pub fn erode(m: &mut PD0Lattice) {
        for i in 0..m.cells() {
            let excess = m.pi[i] - m.d[i];
            m.unlocked[i] = m.anchor[i] && excess >= 0;
            if m.unlocked[i] {
                let erosion = m.d[i].min(excess);
                m.d[i] -= erosion;
                m.reservoir += erosion;
            }
        }
    }

    pub fn siphon(m: &mut PD0Lattice) -> i64 {
        siphon_with_scratch(m, &mut PD0Scratch::default())
    }

    fn siphon_with_scratch(m: &mut PD0Lattice, scratch: &mut PD0Scratch) -> i64 {
        let PD0Scratch { snapshot, incoming } = scratch;
        snapshot.clone_from(&m.d);
        incoming.resize(m.cells(), 0);
        incoming.fill(0);
        let mut gross = 0;
        for j in 0..m.cells() {
            let xj = snapshot[j];
            if xj == 0 {
                continue;
            }
            let (mut found, mut count) = ([0usize; 4], 0);
            for &i in m.neighbors(j) {
                if snapshot[i] > xj && (!m.anchor[i] || m.defends(i, j)) {
                    found[count] = i;
                    count += 1;
                }
            }
            let stronger = &found[..count];
            if stronger.is_empty() {
                continue;
            }
            let strip = if !m.anchor[j] && stronger.iter().any(|&i| m.anchor[i]) {
                xj
            } else {
                ((xj as i128) * ((Q as i128) * (Q as i128) - (xj as i128) * (xj as i128))
                    / ((Q as i128) * (Q as i128))) as i64
            };
            if strip == 0 {
                continue;
            }
            m.d[j] -= strip;
            gross += strip;
            let mut weights = [0i64; 4];
            for (weight, &i) in weights.iter_mut().zip(stronger) {
                *weight = snapshot[i] - xj;
            }
            let mut shares = [0i64; 4];
            numeric::allocate_int_into(strip, &weights[..count], &mut shares[..count]);
            for (&i, &amount) in stronger.iter().zip(&shares[..count]) {
                incoming[i] += amount;
            }
        }
        for i in 0..m.cells() {
            if incoming[i] != 0 {
                let accepted = incoming[i].min(Q - snapshot[i]);
                m.d[i] += accepted;
                m.reservoir += incoming[i] - accepted;
            }
        }
        gross
    }

    pub fn admit(m: &mut PD0Lattice) -> i64 {
        for i in 0..m.cells() {
            if m.anchor[i] && m.d[i] < Q {
                m.anchor[i] = false;
                m.unlocked[i] = false;
                m.pi[i] = 0;
            }
        }
        for i in 0..m.cells() {
            if m.d[i] == Q && !m.anchor[i] && !m.neighbors(i).iter().any(|&j| m.anchor[j]) {
                m.anchor[i] = true;
            }
        }
        let mut drained = 0;
        for j in 0..m.cells() {
            if m.d[j] != 0 && !m.anchor[j] && m.neighbors(j).iter().any(|&i| m.defends(i, j)) {
                drained += m.d[j];
                m.d[j] = 0;
            }
        }
        m.reservoir += drained;
        drained
    }

    pub fn curiosity(m: &mut PD0Lattice, s: &[f64]) {
        let previous = &m.r;
        let mut updated = Vec::with_capacity(m.cells());
        for i in 0..m.cells() {
            if m.anchor[i] {
                let kept = previous[i] * s[i];
                let refreshed = kept + s[i] * (1.0 - kept);
                // A confirmed anchor loses at most a fraction BETA_C of its receptivity per event.
                updated.push(refreshed.max((1.0 - super::BETA_C) * previous[i]));
            } else {
                let local = (1.0 - super::BETA_C) * previous[i]
                    + ((super::BETA_C * s[i]) * m.d[i] as f64) / Q as f64;
                let neighbors = m.neighbors(i);
                let nsum = neighbors.iter().fold(0.0, |sum, &j| sum + previous[j]);
                updated.push(
                    (1.0 - super::BETA_C) * local + (super::BETA_C * nsum) / neighbors.len() as f64,
                );
            }
        }
        m.r = updated;
    }

    pub fn step_event_observed(
        m: &mut PD0Lattice,
        u: f64,
        u_hat: Option<f64>,
        check: bool,
        after_erode: &mut dyn FnMut(&PD0Lattice),
    ) -> Result<(), Pd0Error> {
        let u_hat = match u_hat {
            Some(value) => value,
            None => m.readout(true)?,
        };
        let sensory = m.stimulus(u);
        step_with_stimulus(
            m,
            u,
            u_hat,
            sensory,
            check,
            after_erode,
            &mut PD0Scratch::default(),
        )
    }

    /// Runs one event with `sensory == m.stimulus(u)` already computed by the caller.
    pub(crate) fn step_with_stimulus(
        m: &mut PD0Lattice,
        u: f64,
        u_hat: f64,
        sensory: Vec<f64>,
        check: bool,
        after_erode: &mut dyn FnMut(&PD0Lattice),
        scratch: &mut PD0Scratch,
    ) -> Result<(), Pd0Error> {
        if !((0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&u_hat)) {
            return Err(Pd0Error::OutOfRange { u, u_hat });
        }
        m.s.clone_from(&sensory);
        inject(m, &sensory, (u - u_hat).abs());
        if check {
            m.check(false)?;
        }
        erode(m);
        after_erode(m);
        if check {
            m.check(false)?;
        }
        let mut k = 0u32;
        loop {
            k += 1;
            let mut gross = siphon_with_scratch(m, scratch);
            if check {
                m.check(false)?;
            }
            gross += admit(m);
            if check {
                m.check(true)?;
            }
            if gross == 0 {
                break;
            }
        }
        m.last_settle = k;
        m.total_settle += k as u64;
        curiosity(m, &sensory);
        if check {
            m.check(true)?;
        }
        Ok(())
    }
}
