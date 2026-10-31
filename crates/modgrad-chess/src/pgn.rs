//! A small streaming PGN reader: headers and SAN movetext to UCI moves.
//!
//! [`PgnReader`] iterates the games of any [`BufRead`]. Movetext is reduced to
//! SAN tokens by skipping `{comments}`, `;` comments, `%` escape lines, NAGs
//! (`$n`), `(variations)` (nested) and move numbers, and each token is played
//! on a [`Chess`] position with shakmaty, so a game's moves are legal by
//! construction.
//!
//! The input is untrusted: nothing here panics on malformed text. A line is
//! read at most [`MAX_LINE`] bytes at a time, a game keeps at most
//! [`MAX_MOVETEXT`] bytes of movetext and [`MAX_PLIES`] plies, and invalid
//! UTF-8 is replaced. A bad game is an `Err` item (the reader goes on to the
//! next game) and is counted in [`PgnReader::bad_games`].
//!
//! Games are separated by a blank line after the movetext, or by the next
//! header line. A comment that spans a blank line therefore splits a game; the
//! pieces fail to parse and are counted as bad.

use shakmaty::san::SanPlus;
use shakmaty::{Chess, Position};
use std::fmt;
use std::io::{self, BufRead, Read};

/// Longest line read in one piece; the rest of a longer line is dropped.
pub const MAX_LINE: usize = 1 << 16;
/// Most movetext bytes kept per game.
pub const MAX_MOVETEXT: usize = 1 << 20;
/// Most plies played per game.
pub const MAX_PLIES: usize = 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PgnError {
    /// A line or the movetext exceeded its cap.
    TooLong,
    /// The movetext has no moves.
    NoMoves,
    /// More than [`MAX_PLIES`] plies.
    TooManyPlies,
    /// SAN token `san` is not legal (or not SAN) after `ply` plies.
    IllegalMove { ply: usize, san: String },
    /// A read error; the stream ends after it.
    Io(String),
}

impl fmt::Display for PgnError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PgnError::TooLong => f.write_str("line or movetext too long"),
            PgnError::NoMoves => f.write_str("no moves"),
            PgnError::TooManyPlies => write!(f, "more than {MAX_PLIES} plies"),
            PgnError::IllegalMove { ply, san } => write!(f, "illegal move {san:?} after {ply} plies"),
            PgnError::Io(m) => write!(f, "io: {m}"),
        }
    }
}

impl std::error::Error for PgnError {}

/// A game as read: headers in file order and the movetext, not yet parsed.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RawGame {
    pub headers: Vec<(String, String)>,
    pub movetext: String,
    /// Set when a line or the movetext hit its cap.
    pub truncated: bool,
}

/// A parsed game: headers and the legal moves in UCI.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Game {
    pub headers: Vec<(String, String)>,
    /// UCI moves from the standard start position.
    pub moves: Vec<String>,
}

impl RawGame {
    /// The value of header `key`, if present.
    pub fn header(&self, key: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
    }

    /// The SAN tokens of the movetext (see the module docs for what is skipped).
    pub fn san_tokens(&self) -> Vec<&str> {
        san_tokens(&self.movetext)
    }

    /// Play the movetext from the standard start position.
    pub fn parse(&self) -> Result<Game, PgnError> {
        if self.truncated {
            return Err(PgnError::TooLong);
        }
        let toks = self.san_tokens();
        if toks.is_empty() {
            return Err(PgnError::NoMoves);
        }
        if toks.len() > MAX_PLIES {
            return Err(PgnError::TooManyPlies);
        }
        let mut pos = Chess::default();
        let mut moves = Vec::with_capacity(toks.len());
        for (ply, tok) in toks.iter().enumerate() {
            let bad = || PgnError::IllegalMove { ply, san: tok.chars().take(16).collect() };
            let san = SanPlus::from_ascii(tok.as_bytes()).map_err(|_| bad())?;
            let m = san.san.to_move(&pos).map_err(|_| bad())?;
            moves.push(crate::uci_str(m));
            pos.play_unchecked(m);
        }
        Ok(Game { headers: self.headers.clone(), moves })
    }
}

impl Game {
    pub fn header(&self, key: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
    }
}

fn is_result(t: &str) -> bool {
    matches!(t, "1-0" | "0-1" | "1/2-1/2" | "*")
}

/// SAN tokens of `text`: comments, NAGs, variations, move numbers and the
/// result are dropped; trailing `!` and `?` annotations are stripped.
pub fn san_tokens(text: &str) -> Vec<&str> {
    let b = text.as_bytes();
    let mut out = Vec::new();
    let (mut i, mut depth) = (0usize, 0usize);
    let mut line_start = true;
    while i < b.len() {
        let c = b[i];
        match c {
            b'\n' => {
                line_start = true;
                i += 1;
                continue;
            }
            b'{' => {
                i = b[i..].iter().position(|&x| x == b'}').map_or(b.len(), |p| i + p + 1);
            }
            b';' => {
                i = b[i..].iter().position(|&x| x == b'\n').map_or(b.len(), |p| i + p);
            }
            b'%' if line_start => {
                i = b[i..].iter().position(|&x| x == b'\n').map_or(b.len(), |p| i + p);
            }
            b'(' => {
                depth += 1;
                i += 1;
            }
            b')' => {
                depth = depth.saturating_sub(1);
                i += 1;
            }
            c if c.is_ascii_whitespace() => i += 1,
            _ => {
                let start = i;
                while i < b.len() && !b[i].is_ascii_whitespace() && !matches!(b[i], b'{' | b'}' | b'(' | b')' | b';') {
                    i += 1;
                }
                if depth == 0 {
                    // Token bounds fall on ASCII bytes, so this slice is valid UTF-8.
                    if let Some(t) = san_of(&text[start..i]) {
                        out.push(t);
                    }
                }
            }
        }
        line_start = false;
    }
    out
}

/// The SAN part of one whitespace-delimited token, if it holds one.
fn san_of(tok: &str) -> Option<&str> {
    if tok.starts_with('$') || is_result(tok) {
        return None;
    }
    // Move numbers: `12.`, `12...`, and glued `12.e4`.
    let t = if tok.as_bytes()[0].is_ascii_digit() {
        let after = tok.trim_start_matches(|c: char| c.is_ascii_digit());
        if !after.starts_with('.') {
            return None; // a bare number, or a result like `0-1` caught above
        }
        after.trim_start_matches('.')
    } else {
        tok
    };
    let t = t.trim_end_matches(['!', '?']);
    (!t.is_empty() && !is_result(t) && t != "--" && t != "Z0").then_some(t)
}

/// Streams the games of a [`BufRead`]. As an iterator it yields parsed games
/// (`Err` for a bad one); [`PgnReader::next_raw`] yields them unparsed.
pub struct PgnReader<R> {
    r: R,
    pending: Option<Vec<u8>>,
    eof: bool,
    bad: usize,
}

impl<R: BufRead> PgnReader<R> {
    pub fn new(r: R) -> Self {
        Self { r, pending: None, eof: false, bad: 0 }
    }

    /// Games that failed to parse (or read) so far, by the iterator.
    pub fn bad_games(&self) -> usize {
        self.bad
    }

    /// One line without its newline, at most [`MAX_LINE`] bytes; the flag is
    /// true if the line was longer (the excess is consumed and dropped).
    fn line(&mut self) -> io::Result<Option<(Vec<u8>, bool)>> {
        if let Some(l) = self.pending.take() {
            return Ok(Some((l, false)));
        }
        let mut buf = Vec::new();
        let n = (&mut self.r).take(MAX_LINE as u64).read_until(b'\n', &mut buf)?;
        if n == 0 {
            return Ok(None);
        }
        let mut long = false;
        if buf.last() == Some(&b'\n') {
            buf.pop();
        } else if n == MAX_LINE {
            long = true;
            let mut sink = Vec::new();
            loop {
                sink.clear();
                let m = (&mut self.r).take(MAX_LINE as u64).read_until(b'\n', &mut sink)?;
                if m == 0 || sink.last() == Some(&b'\n') {
                    break;
                }
            }
        }
        if buf.last() == Some(&b'\r') {
            buf.pop();
        }
        Ok(Some((buf, long)))
    }

    /// The next game, unparsed. `Err` is a read error (the stream is over).
    pub fn next_raw(&mut self) -> Option<Result<RawGame, PgnError>> {
        if self.eof {
            return None;
        }
        let mut g = RawGame::default();
        let mut in_moves = false;
        loop {
            let (bytes, long) = match self.line() {
                Ok(Some(l)) => l,
                Ok(None) => {
                    self.eof = true;
                    break;
                }
                Err(e) => {
                    self.eof = true;
                    return Some(Err(PgnError::Io(e.to_string())));
                }
            };
            g.truncated |= long;
            let line = String::from_utf8_lossy(&bytes);
            let t = line.trim();
            if t.is_empty() {
                if in_moves {
                    break;
                }
                continue;
            }
            if t.starts_with('[') {
                if in_moves {
                    self.pending = Some(bytes);
                    break;
                }
                if let Some(h) = header(t) {
                    g.headers.push(h);
                }
                continue;
            }
            in_moves = true;
            if g.movetext.len() + t.len() + 1 > MAX_MOVETEXT {
                g.truncated = true;
                continue;
            }
            g.movetext.push_str(t);
            g.movetext.push('\n');
        }
        (!g.headers.is_empty() || !g.movetext.is_empty()).then_some(Ok(g))
    }
}

impl<R: BufRead> Iterator for PgnReader<R> {
    type Item = Result<Game, PgnError>;

    fn next(&mut self) -> Option<Self::Item> {
        let r = match self.next_raw()? {
            Ok(g) => g.parse(),
            Err(e) => Err(e),
        };
        if r.is_err() {
            self.bad += 1;
        }
        Some(r)
    }
}

/// `[Key "Value"]` to `(Key, Value)`; `\"` and `\\` unescaped.
fn header(line: &str) -> Option<(String, String)> {
    let inner = line.strip_prefix('[')?.trim_end().strip_suffix(']')?;
    let (key, rest) = inner.split_once(char::is_whitespace)?;
    let rest = rest.trim();
    let val = rest.strip_prefix('"')?.strip_suffix('"')?;
    let mut out = String::with_capacity(val.len());
    let mut esc = false;
    for c in val.chars() {
        if esc {
            out.push(c);
            esc = false;
        } else if c == '\\' {
            esc = true;
        } else {
            out.push(c);
        }
    }
    (!key.is_empty()).then(|| (key.to_string(), out))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"[Event "Rated Classical game"]
[Site "https://lichess.org/abcd1234"]
[Date "2013.01.01"]
[White "alice"]
[Black "bob"]
[Result "1-0"]
[UTCDate "2013.01.01"]
[UTCTime "00:00:05"]
[WhiteElo "1500"]
[BlackElo "1480"]
[TimeControl "600+0"]

1. e4 { [%eval 0.2] } e5 2. Nf3 $1 Nc6 3. Bb5 (3. Bc4 Bc5 (3... Nf6 {nested}) 4. c3) 3... a6 4. Ba4 Nf6 5. O-O Be7 ; rest of line
6. Re1 b5 7. Bb3 d6 8. c3 O-O 9. h3 Nb8 10. d4 Nbd7 11. Nbd2 Bb7 12. Bc2 Re8 13. Nf1 Bf8 1-0

[Event "Rated Blitz game"]
[Site "https://lichess.org/zzzz9999"]
[Result "0-1"]

1.e4 e5 2.Nf3 Nc6 3.Bb5 a6 4.Ba4 Nf6 5.Qe2!? b5 6.Bb3 Bc5 7.a4 *

[Event "Promotion"]
[Result "1-0"]

1. h4 g5 2. hxg5 h6 3. gxh6 Nf6 4. h7 Ng8 5. hxg8=Q Rxg8 1-0

[Event "Bad game"]
[Result "1-0"]

1. e4 e5 2. Ke3 Nc6 1-0
"#;

    #[test]
    fn reads_headers_and_skips_noise() {
        let mut r = PgnReader::new(SAMPLE.as_bytes());
        let g = r.next().unwrap().unwrap();
        assert_eq!(g.header("White"), Some("alice"));
        assert_eq!(g.header("UTCTime"), Some("00:00:05"));
        assert_eq!(g.header("TimeControl"), Some("600+0"));
        // Variations, comments, NAGs and the `;` comment leave the main line.
        let main = "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7 f1e1 b7b5 a4b3 d7d6 c2c3 e8g8 h2h3 c6b8 d2d4 b8d7 b1d2 c8b7 b3c2 f8e8 d2f1 e7f8";
        assert_eq!(g.moves.join(" "), main);
        let g2 = r.next().unwrap().unwrap();
        assert_eq!(g2.moves.len(), 13, "glued move numbers, `!?` annotation, `*` result");
        assert_eq!(g2.moves[8], "d1e2");
    }

    #[test]
    fn promotions_and_checks() {
        let mut r = PgnReader::new(SAMPLE.as_bytes());
        r.next();
        r.next();
        let g = r.next().unwrap().unwrap();
        assert!(g.moves.contains(&"h7g8q".to_string()));
        assert_eq!(g.moves.last().unwrap(), "h8g8");
    }

    #[test]
    fn bad_games_are_counted_not_fatal() {
        let mut r = PgnReader::new(SAMPLE.as_bytes());
        let results: Vec<_> = r.by_ref().collect();
        assert_eq!(results.len(), 4);
        assert!(matches!(results[3], Err(PgnError::IllegalMove { ply: 2, .. })));
        assert_eq!(r.bad_games(), 1);
    }

    #[test]
    fn garbage_does_not_panic() {
        let junk: Vec<&[u8]> = vec![
            b"",
            b"\n\n\n",
            b"[",
            b"[Event",
            b"[Event \"x\n\n1. e4",
            b"{ unterminated",
            b"1. e4 ( unterminated variation",
            b"\xff\xfe\x00\x01 1. \xc3",
            b"[White \"\xff\"]\n\n1. e4 e5 2. Nf3 Nc6 1/2-1/2\n",
            b"1. e4 e5 2. Qh8 3. $ 4. -- 5. 0-0",
            b"1... 2... 3.",
        ];
        for j in junk {
            let n = PgnReader::new(j).count();
            assert!(n <= 2);
        }
        let long = vec![b'a'; 3 * MAX_LINE];
        let mut r = PgnReader::new(&long[..]);
        assert!(matches!(r.next(), Some(Err(PgnError::TooLong))));
        let mut long_nl = long.clone();
        long_nl.extend_from_slice(b"\n\n[Event \"ok\"]\n\n1. e4 e5 *\n");
        let games: Vec<_> = PgnReader::new(&long_nl[..]).collect();
        assert!(games.iter().any(|g| g.is_ok()), "the reader recovers after a long line");
    }

    #[test]
    fn san_tokens_basic() {
        assert_eq!(san_tokens("1. e4 e5 2. Nf3 {c} Nc6 $5 (2... d6) 1/2-1/2"), vec!["e4", "e5", "Nf3", "Nc6"]);
        assert_eq!(san_tokens("1.e4 1...e5\n%escape\n% another\n2.Nf3"), vec!["e4", "e5", "Nf3"]);
    }
}
