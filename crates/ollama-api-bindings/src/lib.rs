mod model;
mod model_logger;

mod completion;
pub use completion::create as create_completion;

mod embedding;
pub use embedding::create as create_embedding;
