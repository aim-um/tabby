use std::sync::Arc;

use axum::{extract::State, Json};

use crate::services::health::HealthState;
use tabby_common::{log_request, logging::RequestCategory};

#[utoipa::path(
    get,
    path = "/v1/health",
    tag = "v1",
    responses(
        (status = 200, description = "Success", body = HealthState, content_type = "application/json"),
    ),
    security(
        ("token" = [])
    )
)]
pub async fn health(State(state): State<Arc<HealthState>>) -> Json<HealthState> {
    log_request!(RequestCategory::Health, "GET /v1/health", "Health check request received");
    Json(state.as_ref().clone())
}
