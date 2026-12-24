use pd0::numeric::{fsum, py_pow};
use pd0::PD0Lattice;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

const FNV_OFFSET: u64 = 0xcbf29ce484222325;
const FNV_PRIME: u64 = 0x100000001b3;

/// Maps independent items on all available cores and returns results in input order.
/// Workers pull the next index from a shared counter, so uneven items still balance.
pub fn par_map<I: Sync, T: Send>(items: &[I], f: impl Fn(&I) -> T + Sync) -> Vec<T> {
    let workers = thread::available_parallelism()
        .map_or(1, |count| count.get())
        .min(items.len());
    if workers <= 1 {
        return items.iter().map(f).collect();
    }
    let next = AtomicUsize::new(0);
    let mut done: Vec<(usize, T)> = thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| {
                    let mut out = Vec::new();
                    loop {
                        let k = next.fetch_add(1, Ordering::Relaxed);
                        let Some(item) = items.get(k) else {
                            break out;
                        };
                        out.push((k, f(item)));
                    }
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|handle| handle.join().expect("worker panicked"))
            .collect()
    });
    done.sort_unstable_by_key(|&(k, _)| k);
    done.into_iter().map(|(_, value)| value).collect()
}

pub struct PyRandom {
    mt: [u32; 624],
    index: usize,
    gauss_next: Option<f64>,
}

impl PyRandom {
    pub fn new(seed: i64) -> Self {
        let mut value = seed.unsigned_abs();
        let mut key = Vec::new();
        loop {
            key.push(value as u32);
            value >>= 32;
            if value == 0 {
                break;
            }
        }
        let mut mt = [0u32; 624];
        mt[0] = 19650218;
        for i in 1..624 {
            mt[i] = 1812433253u32
                .wrapping_mul(mt[i - 1] ^ (mt[i - 1] >> 30))
                .wrapping_add(i as u32);
        }
        let (mut i, mut j) = (1, 0);
        for _ in 0..624.max(key.len()) {
            mt[i] = (mt[i] ^ (mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_mul(1664525))
                .wrapping_add(key[j])
                .wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i >= 624 {
                mt[0] = mt[623];
                i = 1;
            }
            if j >= key.len() {
                j = 0;
            }
        }
        for _ in 0..623 {
            mt[i] = (mt[i] ^ (mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_mul(1566083941))
                .wrapping_sub(i as u32);
            i += 1;
            if i >= 624 {
                mt[0] = mt[623];
                i = 1;
            }
        }
        mt[0] = 0x80000000;
        Self {
            mt,
            index: 624,
            gauss_next: None,
        }
    }

    fn u32(&mut self) -> u32 {
        if self.index >= 624 {
            for k in 0..624 {
                let y = (self.mt[k] & 0x80000000) | (self.mt[(k + 1) % 624] & 0x7fffffff);
                self.mt[k] =
                    self.mt[(k + 397) % 624] ^ (y >> 1) ^ if y & 1 != 0 { 0x9908b0df } else { 0 };
            }
            self.index = 0;
        }
        let mut y = self.mt[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680;
        y ^= (y << 15) & 0xefc60000;
        y ^= y >> 18;
        y
    }

    pub fn random(&mut self) -> f64 {
        let a = self.u32() >> 5;
        let b = self.u32() >> 6;
        (a as f64 * 67108864.0 + b as f64) * (1.0 / 9007199254740992.0)
    }

    pub fn getrandbits(&mut self, bits: u32) -> u32 {
        assert!((1..=32).contains(&bits));
        self.u32() >> (32 - bits)
    }

    pub fn randbelow(&mut self, n: usize) -> usize {
        let bits = usize::BITS - n.leading_zeros();
        loop {
            let value = self.getrandbits(bits) as usize;
            if value < n {
                return value;
            }
        }
    }

    pub fn randrange(&mut self, n: usize) -> usize {
        self.randbelow(n)
    }

    pub fn choice<T: Copy>(&mut self, values: &[T]) -> T {
        values[self.randbelow(values.len())]
    }

    pub fn uniform(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.random()
    }

    pub fn gauss(&mut self, mu: f64, sigma: f64) -> f64 {
        let z = match self.gauss_next.take() {
            Some(value) => value,
            None => {
                let x2pi = self.random() * (2.0 * std::f64::consts::PI);
                let g2rad = (-2.0 * (1.0 - self.random()).ln()).sqrt();
                let z = x2pi.cos() * g2rad;
                self.gauss_next = Some(x2pi.sin() * g2rad);
                z
            }
        };
        mu + z * sigma
    }

    pub fn sample2(&mut self, n: usize) -> [usize; 2] {
        if n <= 21 {
            let mut pool: Vec<usize> = (0..n).collect();
            let first = self.randbelow(n);
            let a = pool[first];
            pool[first] = pool[n - 1];
            let second = self.randbelow(n - 1);
            let b = pool[second];
            [a, b]
        } else {
            let mut selected = Vec::with_capacity(2);
            while selected.len() < 2 {
                let candidate = self.randbelow(n);
                if !selected.contains(&candidate) {
                    selected.push(candidate);
                }
            }
            [selected[0], selected[1]]
        }
    }
}

pub fn changepoint_env(seed: i64) -> (Vec<f64>, Vec<usize>) {
    let mut rng = PyRandom::new(seed);
    let mut level = rng.uniform(30.0, 230.0);
    let mut xs = Vec::with_capacity(200);
    let mut changes = Vec::new();
    for t in 0..200 {
        if t > 0 && rng.random() < 0.05 {
            level = rng.uniform(30.0, 230.0);
            changes.push(t);
        }
        xs.push(rng.gauss(level, 10.0));
    }
    (xs, changes)
}

pub fn run_rw(xs: &[f64], alpha: f64) -> Vec<Option<f64>> {
    let mut predictions = vec![None];
    if let Some((&first, remaining)) = xs.split_first() {
        let mut prediction = first;
        for &x in remaining {
            predictions.push(Some(prediction));
            prediction += alpha * (x - prediction);
        }
    }
    predictions
}

pub fn rmse(predictions: &[Option<f64>], xs: &[f64]) -> f64 {
    let errors = predictions[1..]
        .iter()
        .zip(&xs[1..])
        .map(|(prediction, &x)| py_pow(prediction.unwrap() - x, 2.0));
    (fsum(errors) / (xs.len() - 1) as f64).sqrt()
}

pub fn mean(values: &[f64]) -> f64 {
    fsum(values.iter().copied()) / values.len() as f64
}

pub fn stdev(values: &[f64]) -> f64 {
    let average = mean(values);
    (fsum(values.iter().map(|&x| (x - average) * (x - average))) / (values.len() - 1) as f64).sqrt()
}

pub fn median(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let middle = sorted.len() / 2;
    Some(if sorted.len() % 2 == 0 {
        (sorted[middle - 1] + sorted[middle]) / 2.0
    } else {
        sorted[middle]
    })
}

pub fn fnv(data: &[u8]) -> u64 {
    data.iter().fold(FNV_OFFSET, |hash, byte| {
        (hash ^ *byte as u64).wrapping_mul(FNV_PRIME)
    })
}

pub fn fp_int(m: &PD0Lattice) -> u64 {
    let mut bytes = Vec::with_capacity(m.cells() * 18 + 16);
    for &value in m.d() {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    for &value in m.pressure() {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes.extend(m.anchors().iter().map(|&value| value as u8));
    bytes.extend(m.unlocked().iter().map(|&value| value as u8));
    bytes.extend_from_slice(&m.reservoir().to_le_bytes());
    bytes.extend_from_slice(&m.injected().to_le_bytes());
    fnv(&bytes)
}

pub fn fp_f64(values: &[f64]) -> u64 {
    let mut bytes = Vec::with_capacity(values.len() * 8);
    for value in values {
        bytes.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    fnv(&bytes)
}

pub fn full_state_fingerprint(m: &PD0Lattice) -> u64 {
    let mut bytes = Vec::new();
    for &value in m.d() {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    for &value in m.pressure() {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes.extend(m.anchors().iter().map(|&value| value as u8));
    bytes.extend(m.unlocked().iter().map(|&value| value as u8));
    bytes.extend_from_slice(&m.reservoir().to_le_bytes());
    bytes.extend_from_slice(&m.injected().to_le_bytes());
    for &value in m.r().iter().chain(m.sensory()) {
        bytes.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    bytes.extend_from_slice(&m.last_settle().to_le_bytes());
    bytes.extend_from_slice(&m.total_settle().to_le_bytes());
    fnv(&bytes)
}
