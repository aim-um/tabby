use conduit_rs::{Conduit, SamplingParams, SessionHintsConfig};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Starting Rust Conduit test (equivalent to Python test_app_lifecycle.py)");

    // Create first conduit
    let mut c0 = Conduit::new().await?;
    
    // Start session for c0
    let session_id = c0.start_session(
        "app0".to_string(),
        "Gemma-3-7B".to_string(),
        "runtime-sim".to_string(),
        Some(SessionHintsConfig {
            priority: Some(1), // Medium priority
            deadline_ms: Some(1000),
            batchable: Some(false),
        })
    ).await?;
    
    println!("c0 session started with ID: {}", session_id);

    // Generate text with c0
    let sampling = SamplingParams {
        max_new_tokens: 256,
        temperature: None, // Use default
        top_p: None,       // Use default
        top_k: None,       // Use default
    };

    let result = c0.llm_generate("Hello, world!".to_string(), Some(sampling.clone())).await?;
    println!("c0 generated: {}", result.text);
    println!("  Prompt tokens: {}, Completion tokens: {}", 
             result.prompt_tokens, result.completion_tokens);
    println!("  Finish reason: {}", result.finish_reason);

    // Create second conduit
    let mut c1 = Conduit::new().await?;
    
    // Start session for c1
    let session_id = c1.start_session(
        "app1".to_string(),
        "Gemma-3-7B".to_string(),
        "runtime-sim".to_string(),
        Some(SessionHintsConfig {
            priority: Some(1), // Medium priority
            deadline_ms: Some(1000),
            batchable: Some(false),
        })
    ).await?;
    
    println!("c1 session started with ID: {}", session_id);

    // Generate text with c1
    let result = c1.llm_generate("Hello, world!".to_string(), Some(sampling)).await?;
    println!("c1 generated: {}", result.text);
    println!("  Prompt tokens: {}, Completion tokens: {}", 
             result.prompt_tokens, result.completion_tokens);
    println!("  Finish reason: {}", result.finish_reason);

    // Get session info for c0
    let info = c0.get_session_info().await?;
    println!("c0 session info:");
    println!("  Session ID: {}", info.session_id);
    println!("  App comm: {}", info.app_comm);
    println!("  Model: {}", info.model);

    // End sessions
    c0.end_session().await?;
    println!("Successfully ended session for c0");
    
    c1.end_session().await?;
    println!("Successfully ended session for c1");

    println!("Test completed successfully!");
    Ok(())
}
