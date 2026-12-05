//! numpy's default generator (PCG64 seeded by SeedSequence), bit for bit: every seeded draw of the fits (calib, the app's
//! personal tree stage) matches the Python they were ported from.
/// `np.random.default_rng(seed)`: PCG64 from a SeedSequence.
pub struct Rng {
    state: u128,
    inc: u128,
    buffered: Option<u32>,
}

const MULT: u128 = 0x2360_ED05_1FC6_5DA4_4385_DF64_9FCC_F645;

fn hashmix(value: u32, hash: &mut u32) -> u32 {
    let mut value = value ^ *hash;
    *hash = hash.wrapping_mul(0x931e_8875);
    value = value.wrapping_mul(*hash);
    value ^ (value >> 16)
}

fn mixmix(x: u32, y: u32) -> u32 {
    let r = 0xca01_f9ddu32.wrapping_mul(x).wrapping_sub(0x4973_f715u32.wrapping_mul(y));
    r ^ (r >> 16)
}

/// `SeedSequence(seed).generate_state(4, uint64)`.
fn seed_words(seed: u32) -> [u64; 4] {
    let mut hash = 0x43b0_d7e5u32;
    let mut pool = [0u32; 4];
    for (i, word) in pool.iter_mut().enumerate() {
        *word = hashmix(if i == 0 { seed } else { 0 }, &mut hash);
    }
    for src in 0..4 {
        for dst in 0..4 {
            if src != dst {
                pool[dst] = mixmix(pool[dst], hashmix(pool[src], &mut hash));
            }
        }
    }
    let mut hash = 0x8b51_f9ddu32;
    let mut words = [0u32; 8];
    for (i, out) in words.iter_mut().enumerate() {
        let mut data = pool[i % 4] ^ hash;
        hash = hash.wrapping_mul(0x58f3_8ded);
        data = data.wrapping_mul(hash);
        *out = data ^ (data >> 16);
    }
    std::array::from_fn(|i| u64::from(words[2 * i]) | u64::from(words[2 * i + 1]) << 32)
}

impl Rng {
    pub fn new(seed: u32) -> Rng {
        let w = seed_words(seed);
        let (init, sequence) = ((u128::from(w[0]) << 64) | u128::from(w[1]), (u128::from(w[2]) << 64) | u128::from(w[3]));
        let mut r = Rng { state: 0, inc: (sequence << 1) | 1, buffered: None };
        r.step();
        r.state = r.state.wrapping_add(init);
        r.step();
        r
    }

    fn step(&mut self) {
        self.state = self.state.wrapping_mul(MULT).wrapping_add(self.inc);
    }

    fn next64(&mut self) -> u64 {
        self.step();
        (((self.state >> 64) as u64) ^ (self.state as u64)).rotate_right((self.state >> 122) as u32)
    }

    fn next32(&mut self) -> u32 {
        if let Some(v) = self.buffered.take() {
            return v;
        }
        let v = self.next64();
        self.buffered = Some((v >> 32) as u32);
        v as u32
    }

    /// `Generator.integers(0, n)`, n ≤ 2³²−1 (Lemire over the 32-bit stream).
    pub fn below(&mut self, n: u32) -> u32 {
        if n == 1 {
            return 0;
        }
        let mut m = u64::from(self.next32()) * u64::from(n);
        if (m as u32) < n {
            let threshold = (u32::MAX - (n - 1)) % n;
            while (m as u32) < threshold {
                m = u64::from(self.next32()) * u64::from(n);
            }
        }
        (m >> 32) as u32
    }

    /// `Generator.random()`.
    pub fn random(&mut self) -> f64 {
        (self.next64() >> 11) as f64 * (1. / 9007199254740992.)
    }

    /// `Generator.choice(a, len)`, with replacement.
    pub fn choice(&mut self, a: &[usize], size: usize) -> Vec<usize> {
        (0..size).map(|_| a[self.below(a.len() as u32) as usize]).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_rng_matches_numpy() {
        let mut r = Rng::new(1);
        let got: Vec<u32> = (0..5).map(|_| r.below(1000)).collect();
        assert_eq!(got, [473, 511, 755, 950, 34]);
        assert_eq!(r.choice(&[3, 5, 9], 4), [3, 9, 9, 3]);
        assert_eq!(r.choice(&[0, 1, 2, 3, 4, 5, 6], 3), [2, 6, 2]);
        let mut r = Rng::new(3);
        assert_eq!([r.random(), r.random()], [0.08564916714362436, 0.2368105065960997]);
    }
}
