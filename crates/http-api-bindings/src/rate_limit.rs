use async_openai_alt::{
    error::OpenAIError,
    types::{
        ChatCompletionResponseStream, CreateChatCompletionRequest, CreateChatCompletionResponse,
    },
};
use async_trait::async_trait;
use futures::stream::BoxStream;
use leaky_bucket::RateLimiter;
use tabby_inference::{ChatCompletionStream, CompletionOptions, CompletionStream, Embedding};
use tokio::time::{Duration, Instant};
use tracing::{info_span, Instrument};
use std::sync::Mutex;
use std::fs::OpenOptions;
use std::io::Write;
use chrono::Utc;

fn new_rate_limiter(rpm: u64) -> RateLimiter {
    let rps = (rpm as f64 / 60.0).ceil() as usize;
    RateLimiter::builder()
        .initial(rps)
        .interval(Duration::from_secs(1))
        .refill(rps)
        .build()
}

pub struct RateLimitedEmbedding {
    embedding: Box<dyn Embedding>,
    rate_limiter: RateLimiter,
}

pub fn new_embedding(embedding: Box<dyn Embedding>, request_per_minute: u64) -> impl Embedding {
    RateLimitedEmbedding {
        embedding,
        rate_limiter: new_rate_limiter(request_per_minute),
    }
}

#[async_trait]
impl Embedding for RateLimitedEmbedding {
    async fn embed(&self, prompt: &str) -> anyhow::Result<Vec<f32>> {
        self.rate_limiter.acquire(1).await;
        self.embedding
            .embed(prompt)
            .instrument(info_span!("rate_limited_compute_embedding"))
            .await
    }
}

pub struct RateLimitedCompletion {
    completion: Box<dyn CompletionStream>,
    rate_limiter: RateLimiter,
}

pub fn new_completion(
    completion: Box<dyn CompletionStream>,
    request_per_minute: u64,
) -> impl CompletionStream {
    RateLimitedCompletion {
        completion,
        rate_limiter: new_rate_limiter(request_per_minute),
    }
}

#[async_trait]
impl CompletionStream for RateLimitedCompletion {
    async fn generate(&self, prompt: &str, options: CompletionOptions) -> BoxStream<String> {
        self.rate_limiter.acquire(1).await;
        self.completion.generate(prompt, options).await
    }
}

pub struct RateLimitedChatStream {
    completion: Box<dyn ChatCompletionStream>,
    rate_limiter: RateLimiter,
}

// Simple logger for chat requests
struct ChatLogger {
    file: Mutex<std::fs::File>,
}

impl ChatLogger {
    fn new() -> Self {
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open("/tmp/tabby_model_invocations.log")
            .expect("Failed to create model invocation log file");
        
        Self {
            file: Mutex::new(file),
        }
    }

    fn log_chat_request(&self, model: &str, message_count: usize, options: &str, duration_ms: u128, success: bool) {
        let timestamp = Utc::now().format("%Y-%m-%d %H:%M:%S%.3f UTC");
        let status = if success { "SUCCESS" } else { "ERROR" };
        
        let log_entry = format!(
            "[{}] [CHAT_REQUEST] Model: {} - {} messages, options: {}, completed in {}ms - {}\n",
            timestamp, model, message_count, options, duration_ms, status
        );

        if let Ok(mut file) = self.file.lock() {
            let _ = file.write_all(log_entry.as_bytes());
        }
    }
}

lazy_static::lazy_static! {
    static ref CHAT_LOGGER: ChatLogger = ChatLogger::new();
}

pub fn new_chat(
    completion: Box<dyn ChatCompletionStream>,
    request_per_minute: u64,
) -> impl ChatCompletionStream {
    RateLimitedChatStream {
        completion,
        rate_limiter: new_rate_limiter(request_per_minute),
    }
}

#[async_trait]
impl ChatCompletionStream for RateLimitedChatStream {
    async fn chat(
        &self,
        request: CreateChatCompletionRequest,
    ) -> Result<CreateChatCompletionResponse, OpenAIError> {
        let message_count = request.messages.len();
        let model = request.model.clone();
        let options_str = format!(
            "max_tokens={:?}, temperature={:?}, stream=false",
            request.max_tokens, request.temperature
        );
        
        self.rate_limiter.acquire(1).await;
        
        // Measure completion time
        let start_time = Instant::now();
        let result = self.completion.chat(request).await;
        let duration = start_time.elapsed();
        
        // Log complete request information
        let success = result.is_ok();
        CHAT_LOGGER.log_chat_request(&model, message_count, &options_str, duration.as_millis(), success);
        
        result
    }

    async fn chat_stream(
        &self,
        request: CreateChatCompletionRequest,
    ) -> Result<ChatCompletionResponseStream, OpenAIError> {
        let message_count = request.messages.len();
        let model = request.model.clone();
        let options_str = format!(
            "max_tokens={:?}, temperature={:?}, stream=true",
            request.max_tokens, request.temperature
        );
        
        self.rate_limiter.acquire(1).await;
        
        // Measure completion time
        let start_time = Instant::now();
        let result = self.completion.chat_stream(request).await;
        let duration = start_time.elapsed();
        
        // Log complete request information
        let success = result.is_ok();
        CHAT_LOGGER.log_chat_request(&model, message_count, &options_str, duration.as_millis(), success);
        
        result
    }
}
