//! IDX (MNIST / Fashion-MNIST) loader. Pixels scaled to [0, 1], flattened.

use std::io::Read;
use std::path::Path;

pub struct Split {
    pub x: Vec<f32>,
    pub labels: Vec<u8>,
    pub d: usize,
}

impl Split {
    pub fn len(&self) -> usize {
        self.labels.len()
    }
    pub fn is_empty(&self) -> bool {
        self.labels.is_empty()
    }
}

fn read_all(p: &Path) -> std::io::Result<Vec<u8>> {
    let mut v = vec![];
    std::fs::File::open(p)?.read_to_end(&mut v)?;
    Ok(v)
}

fn be32(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

/// Load `{prefix}-images-idx3-ubyte` + `{prefix}-labels-idx1-ubyte` from `dir`
/// (prefix = "train" or "t10k").
pub fn load_idx(dir: &Path, prefix: &str) -> std::io::Result<Split> {
    let img = read_all(&dir.join(format!("{prefix}-images-idx3-ubyte")))?;
    let lab = read_all(&dir.join(format!("{prefix}-labels-idx1-ubyte")))?;
    let bad = |m: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, m.to_string());
    if be32(&img[0..4]) != 2051 {
        return Err(bad("image magic != 2051"));
    }
    if be32(&lab[0..4]) != 2049 {
        return Err(bad("label magic != 2049"));
    }
    let n = be32(&img[4..8]) as usize;
    let rows = be32(&img[8..12]) as usize;
    let cols = be32(&img[12..16]) as usize;
    if be32(&lab[4..8]) as usize != n || img.len() != 16 + n * rows * cols || lab.len() != 8 + n {
        return Err(bad("size mismatch"));
    }
    let x = img[16..].iter().map(|&p| p as f32 / 255.0).collect();
    Ok(Split { x, labels: lab[8..].to_vec(), d: rows * cols })
}

/// One-hot targets for a slice of labels.
pub fn one_hot(labels: &[u8], classes: usize) -> Vec<f32> {
    let mut y = vec![0.0; labels.len() * classes];
    for (i, &l) in labels.iter().enumerate() {
        y[i * classes + l as usize] = 1.0;
    }
    y
}
