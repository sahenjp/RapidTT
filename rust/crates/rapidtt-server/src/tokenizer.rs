//! Text/token boundary of the server.

use rapidtt_formats::Piece;

/// Decodes one reply, holding back partial characters.
pub trait TokenDecoder: Send {
    fn push(&mut self, id: i32) -> String;

    /// Returns what was held back.
    fn finish(&mut self) -> String {
        String::new()
    }
}

pub trait Tokenizer: Send + Sync {
    /// Encodes prompt pieces; only `Piece::Control` may produce control tokens.
    fn encode(&self, pieces: &[Piece]) -> Vec<i32>;

    /// Encodes forced model output, where control spellings must become control tokens.
    fn encode_model_text(&self, text: &str) -> Vec<i32> {
        self.encode(&[Piece::Text(text.to_string())])
    }

    fn decoder(&self) -> Box<dyn TokenDecoder>;
}

/// Byte-level stand-in for `MockEngine`: one token per byte, readable placeholders out.
#[derive(Debug, Clone, Copy)]
pub struct MockTokenizer {
    pub eos_token_id: i32,
}

impl Tokenizer for MockTokenizer {
    fn encode(&self, pieces: &[Piece]) -> Vec<i32> {
        let mut ids = Vec::new();
        for piece in pieces {
            match piece {
                Piece::Control(_) => ids.push(self.eos_token_id),
                Piece::Text(text) => ids.extend(text.bytes().map(i32::from)),
            }
        }
        ids
    }

    fn decoder(&self) -> Box<dyn TokenDecoder> {
        Box::new(*self)
    }
}

impl TokenDecoder for MockTokenizer {
    fn push(&mut self, id: i32) -> String {
        if id == self.eos_token_id {
            String::new()
        } else {
            format!(" t{id}")
        }
    }
}
