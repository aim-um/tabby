use std::sync::Arc;
use std::time::Duration;

use parking_lot::RwLock;
use tonic::transport::{Channel, Endpoint};
use tracing::{debug, info, warn};

use crate::error::ConduitError;
use crate::proto::{
    aimd_service_client::AimdServiceClient,
    aimd_sidecar_service_client::AimdSidecarServiceClient,
    EmbedReply, EmbedRequest, EndSessionRequest, GenerateReply, GenerateRequest, GetSessionInfoReply,
    GetSessionInfoRequest, LlmSamplingParams, SessionHints, StartSessionReply,
    StartSessionRequest, UpdateSessionHintsRequest,
};

#[derive(Debug, Clone)]
pub struct Endpoints {
    pub core: String,
    pub sidecar: Option<String>,
    pub runtime: Option<String>,
}

impl Default for Endpoints {
    fn default() -> Self {
        Self {
            core: "http://localhost:50051".to_string(),
            sidecar: Some("http://localhost:6006".to_string()),
            runtime: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub max_new_tokens: i32,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i32>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            max_new_tokens: 256,
            temperature: None,
            top_p: None,
            top_k: None,
        }
    }
}

impl From<SamplingParams> for LlmSamplingParams {
    fn from(params: SamplingParams) -> Self {
        Self {
            max_new_tokens: params.max_new_tokens,
            temperature: params.temperature,
            top_p: params.top_p,
            top_k: params.top_k,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SessionHintsConfig {
    pub priority: Option<i32>, // 0=Low, 1=Medium, 2=High, 3=Critical
    pub deadline_ms: Option<i64>,
    pub batchable: Option<bool>,
}

impl From<SessionHintsConfig> for SessionHints {
    fn from(hints: SessionHintsConfig) -> Self {
        Self {
            has_hints: true,
            priority: hints.priority.unwrap_or(1), // Default to Medium
            deadline_ms: hints.deadline_ms.unwrap_or(1000),
            batchable: hints.batchable.unwrap_or(false),
        }
    }
}

#[derive(Debug)]
pub struct Conduit {
    core_client: AimdServiceClient<Channel>,
    sidecar_client: AimdSidecarServiceClient<Channel>,
    endpoints: Endpoints,
    session_id: Arc<RwLock<Option<String>>>,
    started: Arc<RwLock<bool>>,
}

impl Conduit {
    /// Create a new Conduit instance
    pub async fn new() -> Result<Self, ConduitError> {
        Self::with_endpoints(Endpoints::default()).await
    }

    /// Create a new Conduit instance with custom endpoints
    pub async fn with_endpoints(endpoints: Endpoints) -> Result<Self, ConduitError> {
        let core_endpoint = Endpoint::from_shared(endpoints.core.clone())?
            .timeout(Duration::from_secs(30))
            .connect_timeout(Duration::from_secs(10));

        let core_channel = core_endpoint.connect().await?;
        let core_client = AimdServiceClient::new(core_channel);

        let sidecar_client = if let Some(sidecar_addr) = &endpoints.sidecar {
            let sidecar_endpoint = Endpoint::from_shared(sidecar_addr.clone())?
                .timeout(Duration::from_secs(30))
                .connect_timeout(Duration::from_secs(10));

            let sidecar_channel = sidecar_endpoint.connect().await?;
            Some(AimdSidecarServiceClient::new(sidecar_channel))
        } else {
            None
        };

        let sidecar_client = sidecar_client.ok_or_else(|| {
            ConduitError::Other("Sidecar endpoint is required".to_string())
        })?;

        Ok(Self {
            core_client,
            sidecar_client,
            endpoints,
            session_id: Arc::new(RwLock::new(None)),
            started: Arc::new(RwLock::new(false)),
        })
    }

    /// Start a new session
    pub async fn start_session(
        &mut self,
        app_comm: String,
        model: String,
        runtime_name: String,
        hints: Option<SessionHintsConfig>,
    ) -> Result<String, ConduitError> {
        if *self.started.read() {
            return Ok(self.session_id.read().clone().unwrap());
        }

        let hints_msg = hints.map(|h| h.into());
        let request = StartSessionRequest {
            app_comm,
            model,
            runtime_name,
            hints: hints_msg,
        };

        debug!("Starting session with request: {:?}", request);

        let response: StartSessionReply = self
            .core_client
            .clone()
            .start_session(request)
            .await?
            .into_inner();

        let session_id = response.session_id;
        info!("Started session with ID: {}", session_id);

        *self.session_id.write() = Some(session_id.clone());
        *self.started.write() = true;

        Ok(session_id)
    }

    /// Update session hints
    pub async fn update_hints(
        &mut self,
        priority: Option<i32>,
        deadline_ms: Option<i64>,
        batchable: Option<bool>,
    ) -> Result<(), ConduitError> {
        let session_id = self.require_session()?;

        // get current hints

        let hints = SessionHints {
            has_hints: true,
            priority: priority.unwrap_or(1),
            deadline_ms: deadline_ms.unwrap_or(1000),
            batchable: batchable.unwrap_or(false),
        };

        let request = UpdateSessionHintsRequest {
            session_id,
            hints: Some(hints),
        };

        debug!("Updating session hints: {:?}", request);

        self.core_client
            .clone()
            .update_session_hints(request)
            .await?;

        Ok(())
    }

    /// End the current session
    pub async fn end_session(&mut self) -> Result<(), ConduitError> {
        let session_id = self.require_session()?;

        let request = EndSessionRequest { session_id };

        debug!("Ending session: {:?}", request);

        self.core_client.clone().end_session(request).await?;

        *self.session_id.write() = None;
        *self.started.write() = false;

        info!("Session ended successfully");

        Ok(())
    }

    /// Get session information
    pub async fn get_session_info(&mut self) -> Result<GetSessionInfoReply, ConduitError> {
        let session_id = self.require_session()?;

        let request = GetSessionInfoRequest { session_id };

        debug!("Getting session info: {:?}", request);

        let response = self
            .core_client
            .clone()
            .get_session_info(request)
            .await?
            .into_inner();

        Ok(response)
    }

    /// Generate text using LLM
    pub async fn llm_generate(
        &mut self,
        prompt: String,
        sampling: Option<SamplingParams>,
    ) -> Result<GenerateReply, ConduitError> {
        let session_id = self.require_session()?;

        let sampling_params = sampling.unwrap_or_default().into();
        let request = GenerateRequest {
            session_id,
            prompt,
            sampling: Some(sampling_params),
        };

        debug!("Generating text with request: {:?}", request);

        let response = self
            .sidecar_client
            .clone()
            .llm_generate(request)
            .await?
            .into_inner();

        debug!("Generated text: {}", response.text);

        Ok(response)
    }

    /// Generate embeddings using LLM
    pub async fn llm_embed(
        &mut self,
        text: String,
    ) -> Result<EmbedReply, ConduitError> {
        let session_id = self.require_session()?;

        let request = EmbedRequest {
            session_id,
            text,
        };

        debug!("Generating embeddings with request: {:?}", request);

        let response = self
            .sidecar_client
            .clone()
            .llm_embed(request)
            .await?
            .into_inner();

        debug!("Generated embeddings with {} dimensions", response.embedding.len());

        Ok(response)
    }

    /// Get the current session ID
    pub fn session_id(&self) -> Option<String> {
        self.session_id.read().clone()
    }

    /// Get the endpoints configuration
    pub fn endpoints(&self) -> &Endpoints {
        &self.endpoints
    }

    /// Check if session is started
    pub fn is_started(&self) -> bool {
        *self.started.read()
    }

    fn require_session(&self) -> Result<String, ConduitError> {
        self.session_id
            .read()
            .clone()
            .ok_or(ConduitError::NoActiveSession)
    }
}

impl Drop for Conduit {
    fn drop(&mut self) {
        if *self.started.read() {
            warn!("Conduit dropped while session was still active");
        }
    }
}
