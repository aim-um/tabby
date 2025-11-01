//!
//! Model invocation logging for Ollama API bindings
//!

use std::sync::Mutex;
use std::fs::OpenOptions;
use std::io::Write;
use chrono::Utc;

pub struct ModelLogger {
    file: Mutex<std::fs::File>,
}

impl ModelLogger {
    pub fn new() -> Self {
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open("/tmp/tabby_model_invocations.log")
            .expect("Failed to create model invocation log file");
        
        Self {
            file: Mutex::new(file),
        }
    }

    pub fn log_model_invocation(&self, operation: &str, model: &str, details: &str) {
        let timestamp = Utc::now().format("%Y-%m-%d %H:%M:%S%.3f UTC");
        
        let log_entry = format!(
            "[{}] [OLLAMA] [{}] Model: {} - {}\n",
            timestamp, operation, model, details
        );

        if let Ok(mut file) = self.file.lock() {
            let _ = file.write_all(log_entry.as_bytes());
        }
    }

    pub fn log_completion_start(&self, model: &str, prompt_length: usize, options: &str) {
        self.log_model_invocation(
            "COMPLETION_START",
            model,
            &format!("Starting completion with prompt length: {}, options: {}", prompt_length, options)
        );
    }

    pub fn log_completion_request(&self, model: &str, prompt_length: usize, options: &str, duration_ms: u128, success: bool) {
        let status = if success { "SUCCESS" } else { "ERROR" };
        self.log_model_invocation(
            "COMPLETION_REQUEST",
            model,
            &format!("Prompt length: {}, options: {}, completed in {}ms - {}", prompt_length, options, duration_ms, status)
        );
    }

    pub fn log_embedding_start(&self, model: &str, prompt_length: usize) {
        self.log_model_invocation(
            "EMBEDDING_START",
            model,
            &format!("Starting embedding with prompt length: {}", prompt_length)
        );
    }

    pub fn log_embedding_request(&self, model: &str, prompt_length: usize, duration_ms: u128, success: bool) {
        let status = if success { "SUCCESS" } else { "ERROR" };
        self.log_model_invocation(
            "EMBEDDING_REQUEST",
            model,
            &format!("Prompt length: {}, completed in {}ms - {}", prompt_length, duration_ms, status)
        );
    }

    pub fn log_chat_start(&self, model: &str, message_count: usize, options: &str) {
        self.log_model_invocation(
            "CHAT_START",
            model,
            &format!("Starting chat with {} messages, options: {}", message_count, options)
        );
    }
}

lazy_static::lazy_static! {
    pub static ref MODEL_LOGGER: ModelLogger = ModelLogger::new();
}

#[macro_export]
macro_rules! log_model_invocation {
    ($operation:expr, $model:expr, $details:expr) => {
        $crate::model_logger::MODEL_LOGGER.log_model_invocation($operation, $model, $details);
    };
}

#[macro_export]
macro_rules! log_completion_start {
    ($model:expr, $prompt_length:expr, $options:expr) => {
        $crate::model_logger::MODEL_LOGGER.log_completion_start($model, $prompt_length, $options);
    };
}

#[macro_export]
macro_rules! log_completion_request {
    ($model:expr, $prompt_length:expr, $options:expr, $duration_ms:expr, $success:expr) => {
        $crate::model_logger::MODEL_LOGGER.log_completion_request($model, $prompt_length, $options, $duration_ms, $success);
    };
}

#[macro_export]
macro_rules! log_embedding_start {
    ($model:expr, $prompt_length:expr) => {
        $crate::model_logger::MODEL_LOGGER.log_embedding_start($model, $prompt_length);
    };
}

#[macro_export]
macro_rules! log_embedding_request {
    ($model:expr, $prompt_length:expr, $duration_ms:expr, $success:expr) => {
        $crate::model_logger::MODEL_LOGGER.log_embedding_request($model, $prompt_length, $duration_ms, $success);
    };
}

#[macro_export]
macro_rules! log_chat_start {
    ($model:expr, $message_count:expr, $options:expr) => {
        $crate::model_logger::MODEL_LOGGER.log_chat_start($model, $message_count, $options);
    };
}
