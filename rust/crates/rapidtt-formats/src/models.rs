//! The model families, and what their formats have in common.

mod deepseek;
mod glimmer;
mod mistral;
mod qwen;
#[cfg(test)]
mod tests;

use crate::error::EncodingError;
use crate::reply::ReplyParser;
use crate::request::{
    normalize_messages, template_options, ChatRequest, Conversation, ImagePart, TemplateOptions,
    ThinkingMode, ToolChoice, ToolDefinition,
};

pub use deepseek::DeepSeekV41Format;
pub use glimmer::GlimmerFormat;
pub use mistral::Mistral5Format;
pub use qwen::Qwen4Format;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ModelFamily {
    DeepSeekV41,
    Glimmer,
    Mistral5,
    Qwen4,
}

impl ModelFamily {
    /// Recognizes served names and release directory names.
    pub fn from_model_name(name: &str) -> Option<Self> {
        let name = name
            .trim_end_matches('/')
            .rsplit('/')
            .next()?
            .to_ascii_lowercase();
        let has = |parts: &[&str]| parts.iter().any(|p| name.contains(p));
        if has(&["deepseek-v4.1", "deepseek-v41", "deepseek_v41"]) {
            Some(ModelFamily::DeepSeekV41)
        } else if has(&["glimmer"]) {
            Some(ModelFamily::Glimmer)
        } else if has(&["mistral-5", "mistral5", "nemochonk"]) {
            Some(ModelFamily::Mistral5)
        } else if has(&["qwen4"]) {
            Some(ModelFamily::Qwen4)
        } else {
            None
        }
    }

    pub fn format(self) -> Box<dyn ChatFormat + Send + Sync> {
        match self {
            ModelFamily::DeepSeekV41 => Box::new(DeepSeekV41Format),
            ModelFamily::Glimmer => Box::new(GlimmerFormat::default()),
            ModelFamily::Mistral5 => Box::new(Mistral5Format),
            ModelFamily::Qwen4 => Box::new(Qwen4Format),
        }
    }
}

/// A part of a prompt or reply.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Piece {
    /// The spelling of a control token of the model.
    Control(&'static str),
    /// Ordinary text, even where it spells a control token.
    Text(String),
}

/// Where in its grammar the reply to a prompt starts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Opening {
    pub reasoning: bool,
    /// Recipient of the message a Glimmer prompt leaves open.
    pub to: Option<&'static str>,
}

/// A rendered conversation.
#[derive(Clone, Debug, PartialEq)]
pub struct Prompt {
    /// Tokenize these, not [`Prompt::text`], so that text of clients cannot inject control tokens.
    pub pieces: Vec<Piece>,
    /// Whether the client gets reasoning.
    pub thinking: bool,
    /// The tools the prompt has; none when `tool_choice` is `none`.
    pub tools: Option<Vec<ToolDefinition>>,
    /// Images in the order of the prompt.
    pub images: Vec<ImagePart>,
    /// Text that makes the reply call a tool; it goes to the model and to the parser.
    pub forced: Option<String>,
    family: ModelFamily,
    opening: Opening,
}

impl Prompt {
    /// Joins the pieces for display, including control token spellings.
    pub fn text(&self) -> String {
        joined(&self.pieces)
    }

    /// Returns the parser that starts where this prompt ends.
    pub fn new_reply_parser(&self) -> Box<dyn ReplyParser + Send> {
        make_parser(
            self.family,
            self.thinking,
            self.tools.as_deref(),
            self.opening,
        )
    }
}

fn make_parser(
    family: ModelFamily,
    thinking: bool,
    tools: Option<&[ToolDefinition]>,
    opening: Opening,
) -> Box<dyn ReplyParser + Send> {
    match family {
        ModelFamily::DeepSeekV41 => Box::new(deepseek::Parser::new(thinking, tools, opening)),
        ModelFamily::Glimmer => Box::new(glimmer::Parser::new(thinking, tools, opening)),
        ModelFamily::Mistral5 => Box::new(mistral::Parser::new(thinking, tools, opening)),
        ModelFamily::Qwen4 => Box::new(qwen::Parser::new(thinking, tools, opening)),
    }
}

/// The conversation format of a model family.
pub trait ChatFormat {
    fn family(&self) -> ModelFamily;

    fn render(&self, req: &ChatRequest) -> Result<Prompt, EncodingError>;

    /// Returns a parser that reads calls of any tool and knows no schemas.
    ///
    /// Use [`Prompt::new_reply_parser`] for the reply to a rendered prompt.
    fn new_reply_parser(&self, thinking: ThinkingMode) -> Box<dyn ReplyParser + Send> {
        let family = self.family();
        // Mistral and Glimmer replies open their reasoning themselves.
        let opened = matches!(family, ModelFamily::DeepSeekV41 | ModelFamily::Qwen4);
        let opening = Opening {
            reasoning: opened && thinking.is_thinking(),
            to: None,
        };
        make_parser(family, thinking.is_thinking(), Some(&[]), opening)
    }
}

/// What every format reads of a request.
struct Input {
    options: TemplateOptions,
    conversation: Conversation,
    tools: Option<Vec<ToolDefinition>>,
    choice: ToolChoice,
    schema: Option<serde_json::Value>,
}

impl Input {
    fn read(req: &ChatRequest, known_kwargs: &[&str]) -> Result<Self, EncodingError> {
        let options = template_options(req, known_kwargs)?;
        let conversation = normalize_messages(&req.messages)?;
        let choice = req.checked_tool_choice()?;
        let tools = req.checked_tools()?.filter(|_| choice != ToolChoice::None);
        Ok(Input {
            options,
            conversation,
            tools,
            choice,
            schema: req.response_schema()?,
        })
    }

    /// Returns `Some(name)` when the reply must call a tool; the name may be open.
    fn forced_call(&self) -> Option<Option<String>> {
        let tools = self.tools.as_ref().filter(|_| self.choice.forces_call())?;
        let only = (tools.len() == 1).then(|| tools[0].name().to_string());
        Some(self.choice.function_name().map(str::to_string).or(only))
    }
}

#[derive(Default)]
struct Builder {
    pieces: Vec<Piece>,
    images: Vec<ImagePart>,
}

impl Builder {
    fn control(&mut self, token: &'static str) {
        self.pieces.push(Piece::Control(token));
    }

    fn text(&mut self, text: impl Into<String>) {
        let text = text.into();
        if !text.is_empty() {
            self.pieces.push(Piece::Text(text));
        }
    }

    fn finish(
        self,
        family: ModelFamily,
        thinking: bool,
        tools: Option<Vec<ToolDefinition>>,
        forced: Option<String>,
        opening: Opening,
    ) -> Prompt {
        Prompt {
            pieces: self.pieces,
            images: self.images,
            thinking,
            tools,
            forced,
            family,
            opening,
        }
    }
}

fn joined(pieces: &[Piece]) -> String {
    pieces
        .iter()
        .map(|p| match p {
            Piece::Control(c) => c,
            Piece::Text(t) => t.as_str(),
        })
        .collect()
}
