# Conduit-rs: Rust Implementation of AIM Conduit

A Rust implementation of the AIM (AI Manager) Conduit library, providing thread-safe client facade for managing model-serving sessions across gRPC services. This library mirrors the functionality of the Python `conduit.py` implementation and is designed for direct integration with Rust applications like Tabby.

## Features

- **Thread-safe session management** across multiple gRPC services
- **Async/await support** with Tokio runtime
- **Error handling** with comprehensive error types
- **Memory safety** with automatic resource management
- **Cross-platform** support (Linux, macOS, Windows)
- **Zero-cost abstractions** for maximum performance

## Architecture

The library manages connections to two gRPC services:
- **Core Service** (`AimdService`): Control-plane operations (session management)
- **Sidecar Service** (`AimdSidecarService`): Data-plane operations (text generation)

## Quick Start

### Adding to Your Project

Add this to your `Cargo.toml`:

```toml
[dependencies]
conduit-rs = { git = "https://github.com/your-repo/conduit-rs" }
tokio = { version = "1.0", features = ["full"] }
```

### Basic Usage

```rust
use conduit_rs::{Conduit, SamplingParams, SessionHintsConfig};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create a new conduit
    let mut conduit = Conduit::new().await?;
    
    // Start a session
    let session_id = conduit.start_session(
        "my_app".to_string(),
        "Gemma-3-7B".to_string(),
        "runtime-sim".to_string(),
        Some(SessionHintsConfig {
            priority: Some(1), // Medium
            deadline_ms: Some(1000),
            batchable: Some(false),
        })
    ).await?;
    
    // Generate text
    let sampling = SamplingParams {
        max_new_tokens: 256,
        temperature: Some(0.7),
        top_p: Some(0.9),
        top_k: Some(40),
    };
    
    let result = conduit.llm_generate(
        "Hello, world!".to_string(),
        Some(sampling)
    ).await?;
    
    println!("Generated: {}", result.text);
    
    // End the session
    conduit.end_session().await?;
    
    Ok(())
}
```

### Advanced Usage with Custom Endpoints

```rust
use conduit_rs::{Conduit, Endpoints};

let endpoints = Endpoints {
    core: "http://aim-core:50051".to_string(),
    sidecar: Some("http://aim-sidecar:6006".to_string()),
    runtime: None,
};

let mut conduit = Conduit::with_endpoints(endpoints).await?;
```

## API Reference

### Core Types

#### `Conduit`
Main client facade for managing sessions and generating text.

#### `Endpoints`
Configuration for gRPC service endpoints:
- `core`: Core service address (default: `http://localhost:50051`)
- `sidecar`: Sidecar service address (default: `http://localhost:6006`)
- `runtime`: Runtime service address (optional)

#### `SamplingParams`
Text generation parameters:
- `max_new_tokens`: Maximum number of tokens to generate
- `temperature`: Sampling temperature (0.0-1.0)
- `top_p`: Nucleus sampling parameter
- `top_k`: Top-k sampling parameter

#### `SessionHintsConfig`
Session configuration hints:
- `priority`: Session priority (0=Low, 1=Medium, 2=High, 3=Critical)
- `deadline_ms`: Session deadline in milliseconds
- `batchable`: Whether the session can be batched

### Main Methods

#### Session Management
- `start_session()`: Start a new session
- `end_session()`: End the current session
- `get_session_info()`: Get session information
- `update_hints()`: Update session hints

#### Text Generation
- `llm_generate()`: Generate text using the LLM

## Integration with Tabby

Since Tabby is written in Rust, you can directly use this library as a dependency:

### 1. Add Dependency

```toml
# In Tabby's Cargo.toml
[dependencies]
conduit-rs = { path = "../conduit-rs" }
```

### 2. Use in Tabby Code

```rust
use conduit_rs::{Conduit, SamplingParams, SessionHintsConfig};

pub struct TabbyConduit {
    conduit: Conduit,
}

impl TabbyConduit {
    pub async fn new() -> Result<Self, Box<dyn std::error::Error>> {
        let conduit = Conduit::new().await?;
        Ok(Self { conduit })
    }
    
    pub async fn start_session(&mut self, model: &str) -> Result<String, Box<dyn std::error::Error>> {
        let session_id = self.conduit.start_session(
            "tabby".to_string(),
            model.to_string(),
            "llama-runtime".to_string(),
            Some(SessionHintsConfig {
                priority: Some(1),
                deadline_ms: Some(5000),
                batchable: Some(false),
            })
        ).await?;
        
        Ok(session_id)
    }
    
    pub async fn generate_completion(&mut self, prompt: &str, max_tokens: u32) -> Result<String, Box<dyn std::error::Error>> {
        let sampling = SamplingParams {
            max_new_tokens: max_tokens as i32,
            temperature: Some(0.1), // Low temperature for code
            top_p: Some(0.9),
            top_k: Some(40),
        };
        
        let result = self.conduit.llm_generate(prompt.to_string(), Some(sampling)).await?;
        Ok(result.text)
    }
    
    pub async fn end_session(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        self.conduit.end_session().await?;
        Ok(())
    }
}
```

### 3. Usage in Tabby

```rust
#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut tabby_conduit = TabbyConduit::new().await?;
    
    // Start session for code completion
    tabby_conduit.start_session("codellama-7b").await?;
    
    // Generate code completion
    let completion = tabby_conduit.generate_completion(
        "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)\n\n# Calculate the 10th Fibonacci number\nresult = fibonacci(",
        20
    ).await?;
    
    println!("Completion: {}", completion);
    
    // End session
    tabby_conduit.end_session().await?;
    
    Ok(())
}
```

## Comparison with Python Version

| Feature | Python | Rust |
|---------|--------|------|
| Thread Safety | `threading.RLock` | `parking_lot::RwLock` |
| Async Support | `asyncio` | `tokio` |
| Error Handling | `ConduitError` | `ConduitError` enum |
| Memory Management | GC | RAII |
| Performance | Good | Excellent |
| Memory Safety | Runtime checks | Compile-time guarantees |
| Integration | FFI required | Direct dependency |

## Error Handling

The library provides comprehensive error handling:

```rust
use conduit_rs::ConduitError;

match conduit.start_session(...).await {
    Ok(session_id) => println!("Session started: {}", session_id),
    Err(ConduitError::Grpc(status)) => eprintln!("gRPC error: {}", status),
    Err(ConduitError::NoActiveSession) => eprintln!("No active session"),
    Err(e) => eprintln!("Other error: {}", e),
}
```

## Building and Testing

```bash
# Build everything
cargo build --release

# Run tests
cargo test

# Run the example
cargo run --example test_app_lifecycle

# Check code quality
cargo clippy
cargo fmt --check

# Generate documentation
cargo doc --open
```

## Dependencies

- **tonic**: gRPC client/server framework
- **tokio**: Async runtime
- **prost**: Protocol Buffers
- **parking_lot**: Fast synchronization primitives
- **tracing**: Logging and diagnostics
- **serde**: Serialization

## Performance Considerations

1. **Session Reuse**: Keep sessions alive for multiple requests when possible
2. **Connection Pooling**: Create multiple conduits for concurrent requests
3. **Async Operations**: Use async/await for non-blocking operations
4. **Error Recovery**: Implement retry logic for transient failures

## License

This project is licensed under the same terms as the original Python AIM project.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Run `cargo test` and `cargo clippy`
6. Submit a pull request
