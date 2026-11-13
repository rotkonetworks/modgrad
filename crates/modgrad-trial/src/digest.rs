//! Canonical digests.

use sha2::{Digest, Sha256};
use std::io::Read;

/// Lower-case hex encoding of a byte slice.
pub fn to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 15) as usize] as char);
    }
    s
}

/// SHA-256 of `bytes` as 64 lower-case hex characters.
pub fn sha256_hex(bytes: &[u8]) -> String {
    to_hex(&Sha256::digest(bytes))
}

/// SHA-256 of everything a reader yields, as 64 lower-case hex characters.
pub fn sha256_hex_reader<R: Read>(mut r: R) -> std::io::Result<String> {
    let mut h = Sha256::new();
    let mut buf = [0u8; 16 * 1024];
    loop {
        let n = r.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(to_hex(&h.finalize()))
}

/// Digest of result rows: `"sha256:"` + hex of SHA-256 over each row's
/// UTF-8 bytes followed by a single `\n`, in order. Rows should be
/// formatted canonically by the caller (fixed precision, fixed field
/// order) so that equal results give equal digests.
pub fn rows_digest<I, S>(lines: I) -> String
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut h = Sha256::new();
    for l in lines {
        h.update(l.as_ref().as_bytes());
        h.update(b"\n");
    }
    format!("sha256:{}", to_hex(&h.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_vector() {
        // printf 'a\nb\n' | sha256sum
        assert_eq!(
            rows_digest(["a", "b"]),
            "sha256:911169ddaaf146aff539f58c26c489af3b892dff0fe283c1c264c65ae5aa59a2"
        );
        assert_eq!(rows_digest(vec![String::from("a"), String::from("b")]), rows_digest(["a", "b"]));
    }

    #[test]
    fn order_and_boundaries_matter() {
        assert_ne!(rows_digest(["a", "b"]), rows_digest(["b", "a"]));
        assert_ne!(rows_digest(["ab"]), rows_digest(["a", "b"]));
    }

    #[test]
    fn empty_is_hash_of_nothing() {
        assert_eq!(
            rows_digest(Vec::<String>::new()),
            "sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }

    #[test]
    fn reader_matches_slice() {
        assert_eq!(sha256_hex_reader(&b"abc"[..]).unwrap(), sha256_hex(b"abc"));
    }
}
