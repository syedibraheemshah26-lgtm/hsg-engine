//! Hybrid tokenizer: words, numbers, punctuation, whitespace, with byte-ngram
//! fallback so code/JSON never produces an unknown token.

use crate::hypervector::HyperVector;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenKind {
    Word,
    Number,
    Punctuation,
    Whitespace,
    ByteNgram,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Token {
    pub text: String,
    pub kind: TokenKind,
}

pub struct Tokenizer;

impl Tokenizer {
    /// Split text into tokens following a deterministic longest-match grammar.
    pub fn tokenize(text: &str) -> Vec<Token> {
        let mut tokens = Vec::new();
        let bytes = text.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            let b = bytes[i];
            if b.is_ascii_whitespace() {
                let start = i;
                while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                    i += 1;
                }
                tokens.push(Token { text: text[start..i].to_string(), kind: TokenKind::Whitespace });
            } else if b.is_ascii_alphabetic() || b == b'_' {
                let start = i;
                while i < bytes.len()
                    && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'$')
                {
                    i += 1;
                }
                tokens.push(Token { text: text[start..i].to_string(), kind: TokenKind::Word });
            } else if b.is_ascii_digit() {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                    i += 1;
                }
                tokens.push(Token { text: text[start..i].to_string(), kind: TokenKind::Number });
            } else {
                let ch = text[i..].chars().next().unwrap();
                let len = ch.len_utf8();
                tokens.push(Token { text: text[i..i + len].to_string(), kind: TokenKind::Punctuation });
                i += len;
            }
        }
        tokens
    }

    /// Fallback tokenization for unknown/byte-level content: produces byte
    /// n-gram tokens so any input has a representation.
    pub fn byte_ngrams(data: &[u8], n: usize) -> Vec<Token> {
        let n = n.max(2);
        let mut out = Vec::new();
        for window in data.windows(n) {
            let s: String = window.iter().map(|&b| format!("{:02x}", b)).collect();
            out.push(Token { text: format!("#{s}"), kind: TokenKind::ByteNgram });
        }
        out
    }

    /// Deterministic token hypervector: seeded hash of the UTF-8 bytes.
    pub fn encode<const WORDS: usize>(token: &str) -> HyperVector<WORDS> {
        HyperVector::from_seed(token.as_bytes(), 0x4853_472D_454E_4731) // "HSG-ENG1"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_words_numbers_punct_whitespace() {
        let toks = Tokenizer::tokenize("Alice owns a red car. Bob owns 3 bikes!\nfn main() {}");
        let texts: Vec<&str> = toks.iter().map(|t| t.text.as_str()).collect();
        assert!(texts.contains(&"Alice"));
        assert!(texts.contains(&"car"));
        assert!(texts.contains(&"."));
        assert!(texts.contains(&"3"));
        assert!(texts.contains(&"!"));
        assert!(texts.contains(&"fn"));
        assert!(texts.contains(&"main"));
        assert!(texts.contains(&"{"));
        // Round-trip preserves the source text.
        assert_eq!(texts.concat(), "Alice owns a red car. Bob owns 3 bikes!\nfn main() {}");
    }

    #[test]
    fn byte_ngram_fallback_covers_arbitrary_bytes() {
        let ngrams = Tokenizer::byte_ngrams(&[0xFF, 0x00, 0xAB, 0xCD], 2);
        assert_eq!(ngrams.len(), 3);
        assert!(ngrams.iter().all(|t| t.kind == TokenKind::ByteNgram));
        // Encoding never yields an "unknown" zero vector.
        let v = Tokenizer::encode::<32>(&ngrams[0].text);
        assert!(v.popcount() > 0);
    }

    #[test]
    fn encoding_is_deterministic() {
        let a = Tokenizer::encode::<16>("red");
        let b = Tokenizer::encode::<16>("red");
        let c = Tokenizer::encode::<16>("blue");
        assert_eq!(a, b);
        assert_ne!(a, c);
    }
}
