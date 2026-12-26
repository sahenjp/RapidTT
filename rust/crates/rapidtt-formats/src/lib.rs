//! Chat formats of the models RapidTT serves.
//!
//! [`request`] checks OpenAI-style requests, [`models`] renders them into the prompt text of each
//! model family and makes the parser of its replies, and [`reply`] has what the parsers share:
//! [`Delta`]s, stop strings and schema-aware tool arguments.
//!
//! Use [`Piece`] to preserve control token boundaries during encoding and decoding.

pub mod error;
pub mod models;
mod pyjson;
pub mod reply;
pub mod request;

pub use error::EncodingError;
pub use models::{
    ChatFormat, DeepSeekV41Format, GlimmerFormat, Mistral5Format, ModelFamily, Piece, Prompt,
    Qwen4Format,
};
pub use reply::{Delta, ParsedToolCall, ReplyParser, StopMatcher, TextArguments};
pub use request::{
    normalize_messages, Block, ChatMessage, ChatRequest, ContentPart, Conversation, ImagePart,
    ImageUrl, Message, MessageContent, Role, ThinkingMode, ToolCall, ToolChoice, ToolDefinition,
    ToolFunction,
};
