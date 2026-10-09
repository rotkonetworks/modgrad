//! Multi-digit addition, one queried output digit (length-generalisation task).
//!
//! Tokens (fixed width `cols`): `cols` column tokens, column i = least
//! significant first, token = 10·a_i + b_i (zero-padded above the operand
//! length), followed by one query token `100 + q`. Answer: digit q of a+b
//! (q = len is the carry-out digit). Digit q depends on every column below
//! it through the carry chain.
//!
//! Length generalisation: train with `len ∈ [1, L]`, evaluate with
//! `len ∈ [L+1, cols-1]` (construct a second task with `min_len = L+1`).

use crate::{hash_seq, split_of, Split, Tagged, Task, TaskSpec};
use rand::{Rng, RngCore};

#[derive(Clone, Debug)]
pub struct AddProblem {
    pub a: Vec<u8>, // little-endian digits, len digits
    pub b: Vec<u8>,
    pub q: usize,
}

pub struct AdditionTask {
    pub min_len: usize,
    pub max_len: usize,
    /// Fixed encoded width (must be > max_len so the carry-out fits).
    pub cols: usize,
}

impl AdditionTask {
    pub fn new(min_len: usize, max_len: usize, cols: usize) -> Self {
        assert!(1 <= min_len && min_len <= max_len && max_len < cols);
        Self { min_len, max_len, cols }
    }
    fn sum_digit(p: &AddProblem) -> u32 {
        let mut carry = 0u32;
        for i in 0..=p.q {
            let (x, y) = (*p.a.get(i).unwrap_or(&0) as u32, *p.b.get(i).unwrap_or(&0) as u32);
            let s = x + y + carry;
            if i == p.q { return s % 10; }
            carry = s / 10;
        }
        unreachable!()
    }
}

impl Task for AdditionTask {
    type Problem = AddProblem;
    fn spec(&self) -> TaskSpec {
        TaskSpec { name: "add".into(), vocab: 100 + self.cols, seq_len: self.cols + 1, n_classes: 10 }
    }
    fn sample(&self, rng: &mut dyn RngCore, split: Split) -> AddProblem {
        loop {
            let len = rng.random_range(self.min_len..=self.max_len);
            let digits = |rng: &mut dyn RngCore| -> Vec<u8> {
                let mut d: Vec<u8> = (0..len).map(|_| rng.random_range(0..10u8)).collect();
                if len > 1 { d[len - 1] = rng.random_range(1..10u8); }
                d
            };
            let a = digits(rng);
            let b = digits(rng);
            let q = rng.random_range(0..=len);
            let p = AddProblem { a, b, q };
            if split_of(self.key(&p)) == split { return p; }
        }
    }
    fn encode(&self, p: &AddProblem) -> Vec<u32> {
        let mut t: Vec<u32> = (0..self.cols)
            .map(|i| 10 * *p.a.get(i).unwrap_or(&0) as u32 + *p.b.get(i).unwrap_or(&0) as u32)
            .collect();
        t.push(100 + p.q as u32);
        t
    }
    fn target(&self, p: &AddProblem) -> u32 { Self::sum_digit(p) }
    fn check(&self, p: &AddProblem, answer: u32) -> f32 { (answer == Self::sum_digit(p)) as u32 as f32 }
    fn key(&self, p: &AddProblem) -> u64 {
        hash_seq(0xADD, p.a.iter().chain(&p.b).map(|&d| d as u64)
            .chain([p.a.len() as u64, p.q as u64]))
    }
}

impl Tagged for AdditionTask {
    fn tag(&self, p: &AddProblem) -> u32 { p.a.len() as u32 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    #[test]
    fn digits_match_u128_sum() {
        let t = AdditionTask::new(1, 12, 13);
        let mut rng = rand::rngs::StdRng::seed_from_u64(3);
        for _ in 0..2000 {
            let p = t.sample(&mut rng, Split::Eval);
            let v = |d: &Vec<u8>| d.iter().rev().fold(0u128, |a, &x| a * 10 + x as u128);
            let s = v(&p.a) + v(&p.b);
            let want = (s / 10u128.pow(p.q as u32) % 10) as u32;
            assert_eq!(t.target(&p), want);
            assert_eq!(t.encode(&p).len(), 14);
        }
    }
}
