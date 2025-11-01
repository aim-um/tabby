pub mod conduit;
pub mod error;

pub use conduit::{Conduit, Endpoints, SamplingParams, SessionHintsConfig};
pub use error::ConduitError;

// Re-export generated protobuf types
pub mod proto {
    tonic::include_proto!("_");
}

#[cfg(test)]
mod tests {
    use crate::conduit::{SamplingParams, SessionHintsConfig};
    use crate::proto::SessionHints;

    #[tokio::test]
    async fn test_conduit_creation() {
        // This test just verifies that the types can be created
        let _sampling = SamplingParams::default();
        let _hints = SessionHintsConfig {
            priority: Some(1),
            deadline_ms: Some(1000),
            batchable: Some(false),
        };
        
        // Note: We can't actually test the gRPC connection without a running server
        // This is just a compilation test
        assert!(true);
    }

    #[test]
    fn test_sampling_params_default() {
        let params = SamplingParams::default();
        assert_eq!(params.max_new_tokens, 256);
        assert!(params.temperature.is_none());
        assert!(params.top_p.is_none());
        assert!(params.top_k.is_none());
    }

    #[test]
    fn test_session_hints_config() {
        let hints = SessionHintsConfig {
            priority: Some(2),
            deadline_ms: Some(2000),
            batchable: Some(true),
        };
        
        let proto_hints: SessionHints = hints.into();
        assert_eq!(proto_hints.priority, 2);
        assert_eq!(proto_hints.deadline_ms, 2000);
        assert_eq!(proto_hints.batchable, true);
        assert_eq!(proto_hints.has_hints, true);
    }

    #[test]
    fn test_embedding_types() {
        // Test that the embedding types can be created
        use crate::proto::{EmbedRequest, EmbedReply};
        
        let request = EmbedRequest {
            session_id: "test_session".to_string(),
            text: "Hello, world!".to_string(),
        };
        
        assert_eq!(request.session_id, "test_session");
        assert_eq!(request.text, "Hello, world!");
        
        let reply = EmbedReply {
            embedding: vec![0.1, 0.2, 0.3, 0.4, 0.5],
            token_count: 5,
        };
        
        assert_eq!(reply.embedding.len(), 5);
        assert_eq!(reply.token_count, 5);
    }
}
