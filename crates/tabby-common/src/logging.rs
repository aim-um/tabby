use std::sync::Mutex;
use std::fs::OpenOptions;
use std::io::Write;
use chrono::Utc;

pub struct RequestLogger {
    file: Mutex<std::fs::File>,
}

impl RequestLogger {
    pub fn new() -> Self {
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open("/tmp/tabby_requests.log")
            .expect("Failed to create log file");
        
        Self {
            file: Mutex::new(file),
        }
    }

    pub fn log_request(&self, category: RequestCategory, endpoint: &str, details: &str) {
        let timestamp = Utc::now().format("%Y-%m-%d %H:%M:%S%.3f UTC");
        let model_call = if category.calls_model() { "MODEL" } else { "NO_MODEL" };
        
        let log_entry = format!(
            "[{}] [{}] [{}] {} - {}\n",
            timestamp, model_call, category, endpoint, details
        );

        if let Ok(mut file) = self.file.lock() {
            let _ = file.write_all(log_entry.as_bytes());
        }
    }
}

#[derive(Debug, Clone)]
pub enum RequestCategory {
    // Model-calling requests
    ChatCompletion,
    CodeCompletion,
    Ingestion,
    RepositoryIndex,
    GraphQLSearch,
    GraphQLCodeSearch,
    GraphQLRepositorySearch,
    GraphQLRepositoryGrep,
    GraphQLThreadRun,
    GraphQLPageRun,
    
    // Non-model requests
    Health,
    Models,
    Settings,
    Auth,
    TokenAuth,
    TokenRefresh,
    Registration,
    UserManagement,
    RepositoryList,
    GraphQLUserQueries,
    GraphQLSettings,
    GraphQLAuth,
    GraphQLSystem,
    UI,
    WebSocket,
    Other,
}

impl RequestCategory {
    pub fn calls_model(&self) -> bool {
        matches!(
            self,
            RequestCategory::ChatCompletion
                | RequestCategory::CodeCompletion
                | RequestCategory::Ingestion
                | RequestCategory::RepositoryIndex
                | RequestCategory::GraphQLSearch
                | RequestCategory::GraphQLCodeSearch
                | RequestCategory::GraphQLRepositorySearch
                | RequestCategory::GraphQLRepositoryGrep
                | RequestCategory::GraphQLThreadRun
                | RequestCategory::GraphQLPageRun
        )
    }
}

impl std::fmt::Display for RequestCategory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self)
    }
}

lazy_static::lazy_static! {
    pub static ref REQUEST_LOGGER: RequestLogger = RequestLogger::new();
}

#[macro_export]
macro_rules! log_request {
    ($category:expr, $endpoint:expr, $details:expr) => {
        $crate::logging::REQUEST_LOGGER.log_request($category, $endpoint, $details);
    };
}
