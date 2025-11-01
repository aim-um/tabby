use thiserror::Error;

#[derive(Error, Debug)]
pub enum ConduitError {
    #[error("gRPC error: {0}")]
    Grpc(#[from] tonic::Status),

    #[error("Transport error: {0}")]
    Transport(#[from] tonic::transport::Error),

    #[error("No active session. Call start_session() first.")]
    NoActiveSession,

    #[error("gRPC channel not ready: {0}")]
    ChannelNotReady(String),

    #[error("Invalid session state: {0}")]
    InvalidState(String),

    #[error("Serialization error: {0}")]
    Serialization(#[from] serde_json::Error),

    #[error("Other error: {0}")]
    Other(String),
}

impl From<String> for ConduitError {
    fn from(s: String) -> Self {
        ConduitError::Other(s)
    }
}

impl From<&str> for ConduitError {
    fn from(s: &str) -> Self {
        ConduitError::Other(s.to_string())
    }
}
