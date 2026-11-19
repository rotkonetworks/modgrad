//! Patch surface: which files a diff touches, and whether sealed files
//! are unchanged.
//!
//! Limits of the diff parser (all fail safe, i.e. a path that is not
//! understood does not match any allowed entry):
//! - Quoted paths are unquoted for `\\` and `\"` only; other escapes
//!   (octal bytes, `\t`, `\n`) are left as written.
//! - Diffs made with `--no-prefix` or custom prefixes are not understood
//!   (a leading `a/` or `b/` is stripped when present).
//! - Unquoted `diff --git` lines whose paths contain spaces are ambiguous
//!   when old and new differ; every candidate split is reported (extra
//!   paths can only make `surface_ok` stricter), and `---`/`+++`/rename/copy
//!   lines normally give the exact paths as well.
//! - Combined (merge) diffs are not handled.

use crate::digest::sha256_hex_reader;
use crate::record::Package;
use std::collections::BTreeSet;
use std::fs::File;
use std::io;
use std::path::Path;

/// Remove one pair of surrounding quotes, resolving `\\` and `\"`.
fn unquote(s: &str) -> String {
    let s = s.trim_end_matches(['\r']);
    if s.len() >= 2 && s.starts_with('"') && s.ends_with('"') {
        let inner = &s[1..s.len() - 1];
        let mut out = String::with_capacity(inner.len());
        let mut it = inner.chars().peekable();
        while let Some(c) = it.next() {
            if c == '\\' && matches!(it.peek(), Some('\\') | Some('"')) {
                out.push(it.next().unwrap());
            } else {
                out.push(c);
            }
        }
        out
    } else {
        s.to_string()
    }
}

fn strip_prefix_ab(p: &str) -> &str {
    p.strip_prefix("a/").or_else(|| p.strip_prefix("b/")).unwrap_or(p)
}

/// Path from a `---` / `+++` header body; `None` for `/dev/null`.
fn header_path(rest: &str) -> Option<String> {
    let rest = rest.trim_end_matches('\r');
    let p = if rest.starts_with('"') {
        unquote(rest)
    } else {
        // git appends a tab (and nothing else) when the path has spaces.
        rest.split('\t').next().unwrap_or("").to_string()
    };
    if p == "/dev/null" || p.is_empty() {
        None
    } else {
        Some(strip_prefix_ab(&p).to_string())
    }
}

fn plain_path(rest: &str) -> Option<String> {
    let p = unquote(rest.trim_end_matches('\r'));
    if p.is_empty() { None } else { Some(p) }
}

/// Paths from the body of a `diff --git` line.
fn diff_git_paths(rest: &str, out: &mut BTreeSet<String>) {
    let rest = rest.trim_end_matches('\r');
    if let Some(r) = rest.strip_prefix('"') {
        // first token quoted: find its closing quote (skipping escapes)
        let b = r.as_bytes();
        let mut i = 0;
        while i < b.len() && b[i] != b'"' {
            i += if b[i] == b'\\' { 2 } else { 1 };
        }
        if i >= b.len() {
            return;
        }
        let first = unquote(&rest[..i + 2]);
        let second = rest[i + 2..].trim_start();
        out.insert(strip_prefix_ab(&first).to_string());
        if !second.is_empty() {
            out.insert(strip_prefix_ab(&unquote(second)).to_string());
        }
        return;
    }
    if let Some(sp) = rest.find(" \"") {
        // unquoted first token, quoted second
        let (a, b) = rest.split_at(sp);
        out.insert(strip_prefix_ab(a).to_string());
        out.insert(strip_prefix_ab(&unquote(b.trim_start())).to_string());
        return;
    }
    let candidates: Vec<usize> = rest.match_indices(" b/").map(|(i, _)| i).collect();
    // Symmetric split: "a/X b/X" (the usual case, including spaces in X).
    for &i in &candidates {
        let (a, b) = (&rest[..i], &rest[i + 1..]);
        if a.strip_prefix("a/") == b.strip_prefix("b/") && a.starts_with("a/") {
            out.insert(strip_prefix_ab(a).to_string());
            return;
        }
    }
    for &i in &candidates {
        out.insert(strip_prefix_ab(&rest[..i]).to_string());
        out.insert(strip_prefix_ab(&rest[i + 1..]).to_string());
    }
}

/// All paths a git-style unified diff changes, old and new, deduplicated
/// and sorted. Sources: `diff --git` lines, `---`/`+++` headers
/// (`/dev/null` ignored), `rename from/to`, `copy from/to`. Hunk bodies are
/// skipped by line count so content lines that look like headers are not
/// misread.
pub fn changed_paths(unified_diff: &str) -> Vec<String> {
    let mut out = BTreeSet::new();
    let (mut old_left, mut new_left) = (0usize, 0usize);
    for line in unified_diff.split('\n') {
        if old_left > 0 || new_left > 0 {
            match line.as_bytes().first() {
                Some(b' ') => {
                    old_left = old_left.saturating_sub(1);
                    new_left = new_left.saturating_sub(1);
                    continue;
                }
                Some(b'-') => {
                    old_left = old_left.saturating_sub(1);
                    continue;
                }
                Some(b'+') => {
                    new_left = new_left.saturating_sub(1);
                    continue;
                }
                Some(b'\\') => continue,
                // blank context line with stripped space
                None => {
                    old_left = old_left.saturating_sub(1);
                    new_left = new_left.saturating_sub(1);
                    continue;
                }
                _ => {
                    old_left = 0;
                    new_left = 0;
                }
            }
        }
        if let Some(h) = line.strip_prefix("@@ -") {
            let mut parts = h.split_whitespace();
            let count = |tok: Option<&str>, plus: bool| -> usize {
                let t = tok.unwrap_or("");
                let t = if plus { t.strip_prefix('+').unwrap_or(t) } else { t };
                match t.split_once(',') {
                    Some((_, c)) => c.parse().unwrap_or(0),
                    None => 1,
                }
            };
            old_left = count(parts.next(), false);
            new_left = count(parts.next(), true);
        } else if let Some(r) = line.strip_prefix("diff --git ") {
            diff_git_paths(r, &mut out);
        } else if let Some(r) = line.strip_prefix("--- ") {
            out.extend(header_path(r));
        } else if let Some(r) = line.strip_prefix("+++ ") {
            out.extend(header_path(r));
        } else if let Some(r) = line
            .strip_prefix("rename from ")
            .or_else(|| line.strip_prefix("rename to "))
            .or_else(|| line.strip_prefix("copy from "))
            .or_else(|| line.strip_prefix("copy to "))
        {
            out.extend(plain_path(r));
        }
    }
    out.into_iter().collect()
}

fn bad_rel(p: &str) -> bool {
    p.starts_with('/') || p.contains('\\') || p.split('/').any(|s| s == "..")
}

/// True iff `changed` is non-empty and every path equals
/// `<package.path>/<entry>` for some surface entry. A trailing slash on
/// `package.path` is ignored; an empty `package.path` means the repo root.
/// Paths or entries with `..`, a leading `/` or a backslash never match.
pub fn surface_ok(changed: &[String], package: &Package) -> bool {
    if changed.is_empty() || bad_rel(&package.path) {
        return false;
    }
    let base = package.path.trim_end_matches('/');
    let allowed: BTreeSet<String> = package
        .surface
        .iter()
        .filter(|e| !e.is_empty() && !bad_rel(e))
        .map(|e| if base.is_empty() { e.clone() } else { format!("{base}/{e}") })
        .collect();
    changed.iter().all(|c| !bad_rel(c) && allowed.contains(c.as_str()))
}

/// Hash every sealed file under `<repo_root>/<package.path>/` and compare
/// with the recorded sha256. A sealed path containing `..`, starting with
/// `/` or containing a backslash, a missing file, or a file that resolves
/// (through symlinks) outside the root gives `Ok(false)`. Other I/O errors
/// are returned.
pub fn sealed_ok(repo_root: &Path, package: &Package) -> io::Result<bool> {
    if bad_rel(&package.path) {
        return Ok(false);
    }
    let root = repo_root.canonicalize()?;
    let base = root.join(package.path.trim_end_matches('/'));
    for s in &package.sealed {
        if s.path.is_empty() || bad_rel(&s.path) {
            return Ok(false);
        }
        let full = match base.join(&s.path).canonicalize() {
            Ok(p) => p,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
            Err(e) => return Err(e),
        };
        if !full.starts_with(&root) || !full.is_file() {
            return Ok(false);
        }
        if sha256_hex_reader(File::open(&full)?)? != s.sha256 {
            return Ok(false);
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::digest::sha256_hex;
    use crate::record::Sealed;

    fn pkg(path: &str, surface: &[&str]) -> Package {
        Package {
            repo: "https://example.org/r".into(),
            commit: "0".repeat(40),
            path: path.into(),
            surface: surface.iter().map(|s| s.to_string()).collect(),
            sealed: vec![],
            weights: None,
        }
    }

    #[test]
    fn modify() {
        let d = "diff --git a/trials/x/src/lib.rs b/trials/x/src/lib.rs\nindex 1..2 100644\n--- a/trials/x/src/lib.rs\n+++ b/trials/x/src/lib.rs\n@@ -1,2 +1,2 @@\n-a\n+b\n c\n";
        assert_eq!(changed_paths(d), vec!["trials/x/src/lib.rs"]);
    }

    #[test]
    fn add_and_delete() {
        let d = "diff --git a/new.rs b/new.rs\nnew file mode 100644\n--- /dev/null\n+++ b/new.rs\n@@ -0,0 +1 @@\n+x\ndiff --git a/old.rs b/old.rs\ndeleted file mode 100644\n--- a/old.rs\n+++ /dev/null\n@@ -1 +0,0 @@\n-y\n";
        assert_eq!(changed_paths(d), vec!["new.rs", "old.rs"]);
    }

    #[test]
    fn rename_and_copy() {
        let d = "diff --git a/a.rs b/b.rs\nsimilarity index 100%\nrename from a.rs\nrename to b.rs\ndiff --git a/c.rs b/d.rs\ncopy from c.rs\ncopy to d.rs\n";
        assert_eq!(changed_paths(d), vec!["a.rs", "b.rs", "c.rs", "d.rs"]);
    }

    #[test]
    fn quoted_and_spaced() {
        let d = "diff --git \"a/with space.rs\" \"b/with space.rs\"\n--- \"a/with space.rs\"\n+++ \"b/with space.rs\"\n";
        assert_eq!(changed_paths(d), vec!["with space.rs"]);
        let d = "diff --git a/with space.rs b/with space.rs\nBinary files a/with space.rs and b/with space.rs differ\n";
        assert_eq!(changed_paths(d), vec!["with space.rs"]);
        let d = "--- a/with space.rs\t\n+++ b/with space.rs\t\n";
        assert_eq!(changed_paths(d), vec!["with space.rs"]);
    }

    #[test]
    fn hunk_content_is_not_a_header() {
        // deleted line "-- x" appears as "--- x"; added "++ y" as "+++ y"
        let d = "diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -1,2 +1,2 @@\n--- x\n+++ y\n z\n";
        // second line is context " z"; old=2 new=2 consumed by 3 lines? -,+,space
        assert_eq!(changed_paths(d), vec!["f"]);
    }

    #[test]
    fn mode_only_and_empty() {
        let d = "diff --git a/s.sh b/s.sh\nold mode 100644\nnew mode 100755\n";
        assert_eq!(changed_paths(d), vec!["s.sh"]);
        assert!(changed_paths("").is_empty());
    }

    #[test]
    fn surface_ok_cases() {
        let p = pkg("trials/x", &["program/src/lib.rs", "program/b.rs"]);
        let ok = vec!["trials/x/program/src/lib.rs".to_string()];
        assert!(surface_ok(&ok, &p));
        assert!(surface_ok(&ok, &pkg("trials/x/", &["program/src/lib.rs"])));
        assert!(surface_ok(&["f.rs".into()], &pkg("", &["f.rs"])));
        // rejecting
        assert!(!surface_ok(&[], &p));
        assert!(!surface_ok(&["trials/x/harness/lib.rs".into()], &p));
        assert!(!surface_ok(&["program/src/lib.rs".into()], &p));
        assert!(!surface_ok(&["trials/x/program/src/lib.rs".into(), "other".into()], &p));
        assert!(!surface_ok(&["trials/x/../x/program/b.rs".into()], &p));
        assert!(!surface_ok(&["f.rs".into()], &pkg("..", &["f.rs"])));
    }

    #[test]
    fn sealed_ok_files() {
        let dir = std::env::temp_dir().join(format!("modgrad-trial-sealed-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("pk/h")).unwrap();
        std::fs::write(dir.join("pk/h/e.rs"), b"hello").unwrap();
        std::fs::write(dir.join("secret"), b"hello").unwrap();
        let mut p = pkg("pk", &["x"]);
        p.sealed = vec![Sealed { path: "h/e.rs".into(), sha256: sha256_hex(b"hello") }];
        assert!(sealed_ok(&dir, &p).unwrap());
        p.sealed[0].sha256 = sha256_hex(b"other");
        assert!(!sealed_ok(&dir, &p).unwrap());
        p.sealed[0] = Sealed { path: "h/missing.rs".into(), sha256: sha256_hex(b"hello") };
        assert!(!sealed_ok(&dir, &p).unwrap());
        for bad in ["../secret", "/etc/passwd", "h\\e.rs"] {
            p.sealed[0] = Sealed { path: bad.into(), sha256: sha256_hex(b"hello") };
            assert!(!sealed_ok(&dir, &p).unwrap(), "{bad}");
        }
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(dir.join("secret"), dir.join("pk/h/link")).unwrap();
            p.sealed[0] = Sealed { path: "h/link".into(), sha256: sha256_hex(b"hello") };
            assert!(sealed_ok(&dir, &p).unwrap()); // inside root: allowed
            let outside = std::env::temp_dir().join(format!("modgrad-trial-out-{}", std::process::id()));
            std::fs::write(&outside, b"hello").unwrap();
            std::os::unix::fs::symlink(&outside, dir.join("pk/h/esc")).unwrap();
            p.sealed[0] = Sealed { path: "h/esc".into(), sha256: sha256_hex(b"hello") };
            assert!(!sealed_ok(&dir, &p).unwrap());
            let _ = std::fs::remove_file(outside);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
